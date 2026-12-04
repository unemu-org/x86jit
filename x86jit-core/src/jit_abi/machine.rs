//! Compiled Machine blocks (decision-29, J1): the helpers their loads and stores
//! call, and which instructions they complete themselves.
//!
//! A compiled Machine block is a faster producer of the interpreted walk's
//! result. It completes a prefix of its block and returns `RET_CONTINUE`,
//! [`RET_MACHINE_DEFER`](super::RET_MACHINE_DEFER) or
//! [`RET_MACHINE_STOP`](super::RET_MACHINE_STOP) with the completed count in
//! [`MemCtx::machine_ordinal`](super::MemCtx::machine_ordinal); the dispatcher
//! charges it and, after a defer, walks the rest of the block on the interpreter.

use super::MemCtx;
use crate::ir::IrOp;
use crate::state::CpuState;
use std::sync::atomic::{AtomicU64, Ordering};

/// Marks a run-time defer (an access helper's or an inline check's) in
/// `MemCtx::machine_ordinal`; an unconditional defer leaves it clear.
pub const HELPER_DEFER: u64 = 1 << 63;

/// A completed far transfer returns RET_LINK with this ordinal tag. Only
/// its cold continuation reads it; ordinary filled edges are unchanged.
pub const FAR_TRANSFER: u64 = 1 << 62;

/// Helper status: the access completed.
pub const ACCESS_DONE: u64 = 0;
/// Helper status: nothing happened; the block defers the instruction.
pub const ACCESS_DEFER: u64 = 1;
/// Store status: the store completed and the vCPU's dispatch word is set, so
/// the block stops after this instruction, as the interpreted walk does
/// (`BlockPass::commit`).
pub const ACCESS_STOP: u64 = 2;

/// [`RET_MACHINE_BOUNDARY`](super::RET_MACHINE_BOUNDARY) outcome bit in
/// `MemCtx::machine_ordinal`: the STI armed its interrupt shadow (SDM Vol 2B
/// §4.3 STI: interrupts are recognized after the next instruction).
pub const BOUNDARY_ARM_STI: u64 = 1;
/// [`RET_MACHINE_BOUNDARY`](super::RET_MACHINE_BOUNDARY) outcome bit: a POPF
/// changed IOPL or NT, which the interpreted walk reports as a context change.
pub const BOUNDARY_CONTEXT: u64 = 2;
/// [`machine_popf`] status bit: the block returns `RET_MACHINE_BOUNDARY`
/// with the status's outcome bits.
pub const BOUNDARY: u64 = 4;
/// [`RET_MACHINE_BOUNDARY`](super::RET_MACHINE_BOUNDARY) outcome bit: the
/// context change is from completed data-segment loads (decision-34 §5).
/// Only these completions may use the dispatcher's unchanged-identity check.
pub const BOUNDARY_SEGMENT_LOAD: u64 = 8;
/// MOV/POP SS holds: SDM Vol 3A §7.8.3; Vol 3C §27.4.2 Table 27-3, bit 1.
pub const BOUNDARY_ARM_SS: u64 = 16;

/// [`RET_MACHINE_STRING`](super::RET_MACHINE_STRING) in
/// `MemCtx::machine_ordinal` (xj-to9.76): the low 32 bits count the steps
/// the string took, one per element, or one for a REP with ECX = 0 (the
/// interpreter's one turn per element, `interp::legacy` `L::String`).
pub const STRING_STEPS: u64 = (1 << 32) - 1;
/// The string instruction completed and RIP holds its successor.
pub const STRING_RETIRED: u64 = 1 << 32;
/// After the counted steps, the next element is the interpreter's: RIP holds
/// the instruction, whose registers name that element.
pub const STRING_DEFER: u64 = 1 << 33;

/// One slot of a vCPU's compiled TLB view (decision-30 §4, decision-32 §3),
/// `repr(C)` because compiled loads and stores read it inline. A tag is the
/// linear page number plus one, so zero is invalid. The supervisor pair
/// keeps J2's offsets; the user pair is appended (decision-32 Q4): a unit's
/// key names its CPL, so its lowering picks the pair at compile time.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct FastEntry {
    /// Supervisor loads may go to this page inline (RAM or ROM).
    pub read_tag: u32,
    /// Supervisor stores may go to this page inline (RAM with a code-tag
    /// word; with paging, a write right for CPL 0 and PTE.D set).
    pub write_tag: u32,
    /// Host address of the page's first byte minus its linear address.
    pub addend: u64,
    /// The live code-tag word of the page's bus frame (`Memory::code_tag_slot`).
    pub tag_word: u64,
    /// The bus frame number, for the store barrier's physical address.
    pub frame: u32,
    /// The frame's bit in `tag_word`.
    pub tag_bit: u32,
    /// CPL-3 loads may go to this page inline: with paging, U set in both
    /// levels (80386 PRM §§6.4.1-6.4.2 Table 6-5; SDM Vol 3A §5.6.1).
    pub user_read_tag: u32,
    /// CPL-3 stores may go to this page inline: with paging, U and W set in
    /// both levels and PTE.D set.
    pub user_write_tag: u32,
    /// Identity bus coordinates for shared interpreter walks. Appended in
    /// the existing padding: compiled entry offsets and stride stay fixed.
    pub bus_read_tag: u32,
    pub bus_write_tag: u32,
    /// Page checked against the backing or source TLB, including refusals.
    /// Cleared with the access tags on mapping or translation changes.
    pub checked_tag: u32,
}

impl FastEntry {
    #[inline(always)]
    fn code_tagged(&self) -> bool {
        debug_assert_ne!(self.tag_word, 0);
        // SAFETY: only called after a write-tag hit. The fill retained the
        // backing's live tag word, and mapping changes clear its entries.
        let word = unsafe { &*(self.tag_word as *const AtomicU64) };
        word.load(Ordering::Relaxed) & (1u64 << self.tag_bit) != 0
    }

    /// Whether a store of `size` bytes at `address`, in this tagged page, may
    /// write code (`Memory::near_code`).
    #[inline(always)]
    fn near_code(&self, memory: &crate::Memory, address: u64, size: u8) -> bool {
        memory.near_code(u64::from(self.frame), address & 0xfff, u64::from(size))
    }
}

/// Slots of the view: direct-mapped on the linear page's low bits.
pub const TLB_SLOTS: usize = 256;
/// Byte offsets inside a [`FastEntry`], for generated code.
pub const ENTRY_READ_TAG: i32 = 0;
pub const ENTRY_WRITE_TAG: i32 = 4;
pub const ENTRY_ADDEND: i32 = 8;
pub const ENTRY_TAG_WORD: i32 = 16;
pub const ENTRY_FRAME: i32 = 24;
pub const ENTRY_TAG_BIT: i32 = 28;
pub const ENTRY_USER_READ_TAG: i32 = 32;
pub const ENTRY_USER_WRITE_TAG: i32 = 36;
/// `log2(size_of::<FastEntry>())`.
pub const ENTRY_SHIFT: i64 = 6;

/// The read and write tag offsets a unit compiled at `cpl` probes.
pub fn tag_offsets(cpl: u8) -> (i32, i32) {
    if cpl == 3 {
        (ENTRY_USER_READ_TAG, ENTRY_USER_WRITE_TAG)
    } else {
        (ENTRY_READ_TAG, ENTRY_WRITE_TAG)
    }
}

/// The compiled view of a vCPU's TLB (decision-30 §4, decision-32 §3).
///
/// With paging off its entries are identity fills from the bus: the linear
/// page's frame after the model's physical mask and A20. A fill reads the
/// region map and the code-tag table, so the view is emptied whenever A20,
/// the mapping or the physical mask it was filled under changes.
///
/// With paging on it is a subset of the vCPU's interpreter TLB
/// (`interp::legacy::paging::Tlb`): every valid entry equals a current entry
/// there, with that entry's frame, rights and D bit. The access miss helpers
/// fill it only from a TLB hit; compiled code never walks. The TLB
/// logs the pages each of its mutations touches, and every compiled entry
/// and every interpreted probe clear those slots (`sync`), so the view never holds a
/// translation the TLB has dropped while compiled code can read it.
///
/// Code-tag words are read live, so a page tagged after the fill is seen by
/// the next store.
///
/// The vCPU's shadow return ring for compiled Machine CALL and RET
/// (decision-31 §2.1) follows the entries, at [`RING_OFFSET`]: Machine code
/// reaches both through `MemCtx::ret_stack`, so `MemCtx` keeps its layout.
// Optimization row: compiled view.
#[repr(C)]
pub struct MachineTlb {
    pub entries: [FastEntry; TLB_SLOTS],
    pub ring: super::RetStack,
    a20: bool,
    paged: bool,
    mask: u32,
    /// With paging on, the TLB (`RefCell<Tlb>`) the view was last synced
    /// with, for the miss helper; zero otherwise. An address, so the view
    /// stays `Send` with its vCPU.
    source: usize,
    /// The remaining steps at the current string entry. The dispatcher
    /// sets this before its first call and before each chained string.
    /// A string's element steps differ from its retired instruction count.
    pub(crate) budget: u64,
    sync_context: Option<(u32, u32, u8, u32)>,
    // A pending mutation log is visible without borrowing its TLB.
    sync_signal: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    // Clock::Tlb: mirror paged fills/clears so audits visit only valid slots.
    #[cfg(debug_assertions)]
    debug_valid: [u64; TLB_SLOTS / 64],
}

/// String-only state. Ordinary entry and chain code never reads these fields.
// Optimization row: string run state.
#[derive(Default)]
pub(crate) struct StringRun {
    pub lifetime: Option<std::sync::Arc<crate::code_lifetime::CodeLifetime>>,
    pub ctx: usize,
    pub active: bool,
    pub before: crate::state::Flags,
    pub cursor: [u64; 4],
    pub result: Option<StringChainResult>,
}

pub(crate) struct StringChainResult {
    pub code: u64,
    pub ordinal: u64,
    pub prefix_steps: u64,
    pub prefix_retired: u64,
    pub epoch: u64,
    pub link_slot: u64,
}

/// Byte offset of [`MachineTlb::ring`], for generated code.
pub const RING_OFFSET: i64 = std::mem::offset_of!(MachineTlb, ring) as i64;

impl Default for MachineTlb {
    fn default() -> Self {
        Self {
            entries: [FastEntry::default(); TLB_SLOTS],
            ring: super::RetStack::new(),
            a20: false,
            paged: false,
            mask: 0,
            source: 0,
            budget: 0,
            sync_context: None,
            sync_signal: None,
            #[cfg(debug_assertions)]
            debug_valid: [0; TLB_SLOTS / 64],
        }
    }
}

type PagedTlb = std::cell::RefCell<crate::interp::legacy::paging::Tlb>;

// The view's entries are a subset of the TLB's, cleared with its view log,
// and hold host addresses of one memory mapping (xj-zw2.5).
impl crate::vm::invalidation::Assumes for MachineTlb {
    const ASSUMES: crate::vm::invalidation::ClockSet = crate::vm::invalidation::ClockSet::of(&[
        crate::vm::invalidation::Clock::Tlb,
        crate::vm::invalidation::Clock::Mapping,
    ]);
}

/// Test-only: the slots of `entries` that hold an entry.
#[cfg(any(test, feature = "test-hooks"))]
fn populated<'a>(entries: impl IntoIterator<Item = &'a FastEntry>) -> u64 {
    entries
        .into_iter()
        .filter(|e| e.checked_tag | e.read_tag | e.user_read_tag | e.bus_read_tag != 0)
        .count() as u64
}

impl MachineTlb {
    /// Empty the view unless it was filled under this A20 line, mask and
    /// paging state: a PG change in either direction empties it.
    /// A mapping change empties it at run entry (`compiled::State::begin_run`).
    #[inline(always)]
    pub(crate) fn reconcile(&mut self, a20: bool, mask: u32, paged: bool) {
        if self.a20 != a20 || self.mask != mask || self.paged != paged {
            self.flush();
            self.a20 = a20;
            self.mask = mask;
            self.paged = paged;
            self.source = 0;
            self.sync_context = None;
            self.sync_signal = None;
        }
    }

    #[cfg(debug_assertions)]
    pub(crate) fn assert_tlb_unchanged(&self) -> impl Drop {
        struct Guard {
            source: usize,
            before: Option<crate::interp::legacy::paging::DebugTlbStamp>,
        }
        impl Guard {
            fn stamp(&self) -> Option<crate::interp::legacy::paging::DebugTlbStamp> {
                if self.source == 0 {
                    return None;
                }
                // SAFETY: the run retains the source TLB until this chain returns.
                Some(
                    unsafe { &*(self.source as *const PagedTlb) }
                        .borrow()
                        .debug_stamp(),
                )
            }
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    return;
                }
                debug_assert_eq!(
                    self.before,
                    self.stamp(),
                    "a compiled chain must preserve TLB generation, context and view log length"
                );
            }
        }
        let mut guard = Guard {
            source: self.source,
            before: None,
        };
        guard.before = guard.stamp();
        guard
    }

    #[cold]
    pub(crate) fn flush(&mut self) {
        #[cfg(any(test, feature = "test-hooks"))]
        crate::vm::invalidation::refused(
            crate::vm::invalidation::Dependent::CompiledView,
            populated(&self.entries),
        );
        self.entries = [FastEntry::default(); TLB_SLOTS];
        #[cfg(debug_assertions)]
        self.debug_valid.fill(0);
    }

    /// With paging on, before a compiled entry or interpreted probe: clear the slots of every
    /// page the TLB changed since the last sync (decision-32 §3 rule 2), and
    /// name the TLB the miss helper fills from. Clearing is always safe:
    /// the view is a subset of the TLB, not a copy of it. The TLB is first
    /// reconciled with `cpu` (one compare of its context), so a changed CR3,
    /// CR0.WP or A20 empties both before the view is read: write tags granted
    /// under WP = 0 cannot outlive a WP change, whatever path reached here.
    #[inline(always)]
    pub(crate) fn sync(&mut self, cpu: &CpuState, tlb: &PagedTlb) {
        debug_assert!(self.paged);
        let context = crate::interp::legacy::paging::translation_context(cpu);
        let source = std::ptr::from_ref(tlb) as usize;
        if self.source == source
            && self.sync_context == Some(context)
            && self
                .sync_signal
                .as_ref()
                .is_some_and(|s| !s.load(Ordering::Relaxed))
        {
            #[cfg(any(test, feature = "test-hooks"))]
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::CompiledView);
            #[cfg(debug_assertions)]
            // A caller may retain the mutable borrow across a no-op sync.
            if let Ok(tlb) = tlb.try_borrow() {
                tlb.assert_context(cpu);
                debug_assert!(tlb.view_log_empty());
                self.assert_subset(cpu, &tlb);
            }
            return;
        }
        if self.source != source {
            self.flush();
            self.sync_signal = None;
        }
        self.source = source;
        self.sync_context = Some(context);
        let mut tlb = tlb.borrow_mut();
        if self.sync_signal.is_none() {
            self.sync_signal = Some(tlb.view_signal());
        }
        tlb.reconcile(cpu);
        if !tlb.view_log_empty() {
            self.clear_logged(&mut tlb);
        }
    }

    #[cold]
    #[inline(never)]
    fn clear_logged(&mut self, tlb: &mut crate::interp::legacy::paging::Tlb) {
        match tlb.take_view_log() {
            None => self.flush(),
            Some(pages) => {
                for page in pages {
                    #[cfg(any(test, feature = "test-hooks"))]
                    crate::vm::invalidation::refused(
                        crate::vm::invalidation::Dependent::CompiledView,
                        populated([&self.entries[page as usize % TLB_SLOTS]]),
                    );
                    self.entries[page as usize % TLB_SLOTS] = FastEntry::default();
                    #[cfg(debug_assertions)]
                    {
                        let index = page as usize % TLB_SLOTS;
                        self.debug_valid[index / 64] &= !(1 << (index % 64));
                    }
                }
            }
        }
    }

    /// Fill the slot of `linear`'s page after a completed helper access: an
    /// identity entry when its whole bus frame is RAM or ROM in the backing.
    #[cold]
    #[inline(never)]
    fn fill(&mut self, cpu: &CpuState, memory: &crate::Memory, mask: u32, linear: u32) {
        self.fill_unpaged(cpu.legacy.a20_enabled != 0, memory, mask, linear);
    }

    fn fill_unpaged(&mut self, a20: bool, memory: &crate::Memory, mask: u32, linear: u32) {
        if self.paged || self.mask != mask || self.a20 != a20 {
            return;
        }
        let page = linear >> 12;
        if self.entries[page as usize % TLB_SLOTS].checked_tag == page + 1 {
            return;
        }
        let base = u64::from(page) << 12;
        let (frame, _) = crate::legacy::physical_span_with_gate(a20, mask, base, 1);
        let Some((host, writable)) = memory.fast_frame(frame) else {
            self.entries[page as usize % TLB_SLOTS] = FastEntry {
                checked_tag: page + 1,
                ..FastEntry::default()
            };
            return;
        };
        let tag = memory.code_tag_slot(frame >> 12);
        let write = if writable && tag.is_some() {
            page + 1
        } else {
            0
        };
        // No page protection exists with PG = 0: both privileges alike.
        self.entries[page as usize % TLB_SLOTS] = FastEntry {
            read_tag: page + 1,
            write_tag: write,
            addend: host.wrapping_sub(base),
            tag_word: tag.map_or(0, |(word, _)| word as u64),
            frame: (frame >> 12) as u32,
            tag_bit: tag.map_or(0, |(_, bit)| bit),
            user_read_tag: page + 1,
            user_write_tag: write,
            bus_read_tag: if frame == base { page + 1 } else { 0 },
            bus_write_tag: if frame == base { write } else { 0 },
            checked_tag: page + 1,
        };
    }

    /// Paged (decision-32 §3): fill the slot of `linear`'s page from the
    /// TLB entry the helper's access just hit. The tags are the
    /// interpreter's own rights for the CPU state now (`permitted`, WP and
    /// the model included), a write tag needs PTE.D, and the frame must be
    /// one RAM or ROM region of the backing, RAM with a code-tag word for a
    /// write tag.
    #[cold]
    #[inline(never)]
    fn fill_paged(&mut self, cpu: &CpuState, memory: &crate::Memory, linear: u32) {
        if !self.paged || self.source == 0 {
            return;
        }
        // SAFETY: `sync` set it at this compiled entry from the vCPU's live
        // paging state, which outlives the compiled call.
        let cell = unsafe { &*(self.source as *const PagedTlb) };
        self.fill_from(cpu, memory, &cell.borrow(), linear);
    }

    #[cold]
    #[inline(never)]
    fn fill_from(
        &mut self,
        cpu: &CpuState,
        memory: &crate::Memory,
        tlb: &crate::interp::legacy::paging::Tlb,
        linear: u32,
    ) {
        let page = linear >> 12;
        if self.entries[page as usize % TLB_SLOTS].checked_tag == page + 1 {
            return;
        }
        #[cfg(debug_assertions)]
        {
            let index = page as usize % TLB_SLOTS;
            self.debug_valid[index / 64] &= !(1 << (index % 64));
        }
        let Some(rights) = crate::interp::legacy::paging::view_rights(cpu, tlb, linear) else {
            // A later TLB fill logs this slot before the next probe.
            self.entries[page as usize % TLB_SLOTS] = FastEntry {
                checked_tag: page + 1,
                ..FastEntry::default()
            };
            return;
        };
        let base = u64::from(page) << 12;
        let (frame, _) = crate::legacy::physical_span(cpu, u32::MAX, u64::from(rights.frame), 1);
        let Some((host, writable)) = memory.fast_frame(frame) else {
            self.entries[page as usize % TLB_SLOTS] = FastEntry {
                checked_tag: page + 1,
                ..FastEntry::default()
            };
            return;
        };
        let tag = memory.code_tag_slot(frame >> 12);
        let writes = writable && tag.is_some();
        let tag_of = |ok: bool| if ok { page + 1 } else { 0 };
        self.entries[page as usize % TLB_SLOTS] = FastEntry {
            read_tag: page + 1,
            write_tag: tag_of(writes && rights.supervisor_write),
            addend: host.wrapping_sub(base),
            tag_word: tag.map_or(0, |(word, _)| word as u64),
            frame: (frame >> 12) as u32,
            tag_bit: tag.map_or(0, |(_, bit)| bit),
            user_read_tag: tag_of(rights.user_read),
            user_write_tag: tag_of(writes && rights.user_write),
            bus_read_tag: 0,
            bus_write_tag: 0,
            checked_tag: page + 1,
        };
        #[cfg(debug_assertions)]
        {
            let index = page as usize % TLB_SLOTS;
            self.debug_valid[index / 64] |= 1 << (index % 64);
            self.assert_subset(cpu, tlb);
        }
    }

    /// Decision-32 §3: every valid entry equals a current TLB entry, with
    /// its frame and no right or D bit the TLB does not hold.
    #[cfg(debug_assertions)]
    fn assert_subset(&self, cpu: &CpuState, tlb: &crate::interp::legacy::paging::Tlb) {
        for (word, &valid) in self.debug_valid.iter().enumerate() {
            let mut bits = valid;
            while bits != 0 {
                let index = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let entry = &self.entries[index];
                let tag =
                    entry.read_tag | entry.write_tag | entry.user_read_tag | entry.user_write_tag;
                if tag == 0 {
                    continue;
                }
                let page = entry.read_tag.wrapping_sub(1);
                assert!(
                    entry.read_tag != 0 && page as usize % TLB_SLOTS == index,
                    "a view slot {index} without its page: {entry:?}"
                );
                let rights = crate::interp::legacy::paging::view_rights(cpu, tlb, page << 12)
                    .unwrap_or_else(|| panic!("view page {page:#x} has no TLB entry"));
                let (frame, _) =
                    crate::legacy::physical_span(cpu, u32::MAX, u64::from(rights.frame), 1);
                assert_eq!(u64::from(entry.frame), frame >> 12, "view page {page:#x}");
                assert!(entry.write_tag == 0 || rights.supervisor_write, "{page:#x}");
                assert!(entry.user_read_tag == 0 || rights.user_read, "{page:#x}");
                assert!(entry.user_write_tag == 0 || rights.user_write, "{page:#x}");
            }
        }
    }
}

/// Transient dispatcher storage, excluded from cloned architectural images.
#[repr(transparent)]
#[derive(Default)]
pub struct OperandViewHandle(usize);
impl Clone for OperandViewHandle {
    fn clone(&self) -> Self {
        Self::default()
    }
}
impl std::fmt::Debug for OperandViewHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OperandViewHandle")
    }
}
#[derive(Clone, Copy, Default)]
pub(crate) struct OperandViewToken(usize);
impl OperandViewHandle {
    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.0 = 0;
    }

    #[inline(always)]
    pub(crate) fn is_active(&self) -> bool {
        self.0 != 0
    }

    /// # Safety
    /// The view stays fixed until this handle is cleared. The owning dispatch
    /// guard clears it on every return and unwind from the exclusive run.
    #[inline(always)]
    pub(crate) unsafe fn publish(&mut self, view: *const OperandView) {
        debug_assert!(self.0 == 0 || self.0 == view as usize);
        self.0 = view as usize;
    }

    pub(crate) fn token(&self) -> OperandViewToken {
        OperandViewToken(self.0)
    }
}
impl OperandViewToken {
    #[inline(always)]
    pub(crate) fn with<R>(self, run: impl for<'a> FnOnce(&'a OperandView) -> R) -> Option<R> {
        if self.0 == 0 {
            return None;
        }
        // SAFETY: tokens originate in the dispatcher scope below and remain
        // in that run's private adapters. The callback cannot return a borrow.
        Some(run(unsafe { &*(self.0 as *const OperandView) }))
    }
}

pub(crate) struct OperandScope {
    cpu: std::ptr::NonNull<CpuState>,
}
impl OperandScope {
    /// # Safety
    /// Both pointers stay at these addresses until the dispatcher returns;
    /// its private execution storage retains the view throughout that call.
    /// No other scope for this CPU is active.
    #[inline(always)]
    pub(crate) unsafe fn enter(cpu: *mut CpuState, view: *const OperandView) -> Self {
        // SAFETY: the dispatcher's pointers, as required above.
        let handle = unsafe { std::ptr::addr_of_mut!((*cpu).machine_operand_view.0) };
        // SAFETY: this scope alone publishes the transient handle.
        unsafe {
            debug_assert_eq!(*handle, 0);
            *handle = view as usize;
        }
        // SAFETY: the live CPU pointer required by this scope is non-null.
        Self {
            cpu: unsafe { std::ptr::NonNull::new_unchecked(cpu) },
        }
    }
}
impl Drop for OperandScope {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: the dispatcher retains its CPU until this guard is dropped.
        unsafe {
            (*self.cpu.as_ptr()).machine_operand_view.0 = 0;
        }
    }
}

/// Per-vCPU view storage. No allocation until an operand or compiled entry uses it.
// Optimization row: operand view.
#[derive(Default)]
pub(crate) struct OperandView {
    inner: std::cell::UnsafeCell<OperandStorage>,
    mapping: Option<std::sync::Arc<()>>,
}

// As `MachineTlb`'s, whose storage it is: `begin_memory` compares the
// mapping, `entry` reconciles and syncs with the TLB.
impl crate::vm::invalidation::Assumes for OperandView {
    const ASSUMES: crate::vm::invalidation::ClockSet =
        <MachineTlb as crate::vm::invalidation::Assumes>::ASSUMES;
}

#[derive(Default)]
struct OperandStorage {
    active: usize,
    owned: Option<Box<MachineTlb>>,
}

#[allow(clippy::too_many_arguments)]
impl OperandView {
    pub(crate) fn begin_run(&mut self, mapping: std::sync::Arc<()>) {
        if self
            .mapping
            .as_ref()
            .is_none_or(|old| !std::sync::Arc::ptr_eq(old, &mapping))
        {
            let storage = self.inner.get_mut();
            if storage.active != 0 {
                // SAFETY: active names the owning box or the attached compiled
                // cell, both retained by this vCPU's execution storage.
                unsafe { &mut *(storage.active as *mut MachineTlb) }.flush();
            }
            self.mapping = Some(mapping);
        }
    }

    /// Avoid cloning a mapping identity on every interpreted run. An unused
    /// view has no addresses to invalidate; its first following run clears it.
    #[inline(always)]
    pub(crate) fn begin_memory(&mut self, memory: &crate::Memory) {
        if self.inner.get_mut().active == 0
            || self
                .mapping
                .as_ref()
                .is_some_and(|id| memory.is_mapping_identity(id))
        {
            return;
        }
        self.begin_run(memory.mapping_identity());
    }

    /// Transfer the interpreted allocation into a stable compiled cell. This
    /// happens before the run's first operand; no cell reference is active.
    pub(crate) fn attach(&mut self, compiled: &std::cell::UnsafeCell<MachineTlb>) {
        let storage = self.inner.get_mut();
        if storage.active == compiled.get() as usize {
            return;
        }
        debug_assert!(storage.active == 0 || storage.owned.is_some());
        if let Some(owned) = storage.owned.take() {
            // SAFETY: attachment precedes the run, with this vCPU as sole owner.
            unsafe {
                *compiled.get() = *owned;
            }
        }
        storage.active = compiled.get() as usize;
    }

    #[inline(always)]
    pub(crate) fn prepare_unpaged(&self, cpu: &CpuState, mask: u32) {
        // Compiled paged helpers also use physical LegacyAccess adapters.
        // They must retain the linear view and its source for later helpers.
        if cpu.legacy.cr0 & PAGING != 0 {
            return;
        }
        // SAFETY: this vCPU alone accesses its view; the borrow ends before
        // any backing callback or compiled call can run.
        let storage = unsafe { &mut *self.inner.get() };
        if storage.active != 0 {
            // SAFETY: the active cell is retained by this vCPU's owner.
            unsafe { &mut *(storage.active as *mut MachineTlb) }.reconcile(
                cpu.legacy.a20_enabled != 0,
                mask,
                false,
            );
        }
    }

    #[cold]
    #[inline(never)]
    fn allocate(
        storage: &mut OperandStorage,
        a20: bool,
        mask: u32,
        paged: bool,
    ) -> &mut MachineTlb {
        let mut view = Box::<MachineTlb>::default();
        #[cfg(any(test, feature = "test-hooks"))]
        VIEW_ALLOCATIONS.with(|n| n.set(n.get() + 1));
        view.reconcile(a20, mask, paged);
        storage.active = std::ptr::from_mut(&mut *view) as usize;
        storage.owned.insert(view)
    }

    #[inline(always)]
    fn unpaged_entry<const ROUTED: bool>(
        &self,
        cpu: &CpuState,
        memory: &crate::Memory,
        mask: u32,
        linear: u64,
        size: u8,
        write: bool,
        reconciled: bool,
    ) -> Option<(u64, u64)> {
        if ROUTED || view_off() {
            return None;
        }
        let page = (linear as u32) >> 12;
        let tag = page + 1;
        let eligible = || {
            linear <= u64::from(u32::MAX)
                && (linear & 0xfff) + u64::from(size) <= 0x1000
                && cpu.mmio_parts_len == 0
                && cpu.legacy.cr0 & PAGING == 0
        };
        let permits = |entry: &FastEntry| {
            (if write {
                entry.write_tag
            } else {
                entry.read_tag
            }) == tag
        };
        let prove = |entry: &FastEntry| {
            if !permits(entry) || !eligible() || (write && entry.code_tagged()) {
                return None;
            }
            debug_assert_eq!(
                u64::from(entry.frame) << 12,
                crate::legacy::physical_span(cpu, mask, linear & !0xfff, 1).0,
                "an unpaged view hit must equal the gated frame"
            );
            count_view_hit();
            Some((
                entry.addend.wrapping_add(linear),
                (u64::from(entry.frame) << 12) | (linear & 0xfff),
            ))
        };
        // SAFETY: this vCPU alone accesses the retained view storage.
        let storage = unsafe { &mut *self.inner.get() };
        if storage.active != 0 {
            // SAFETY: the owner retains the interpreted or compiled cell.
            let view = unsafe { &*(storage.active as *const MachineTlb) };
            if reconciled
                || (!view.paged && view.mask == mask && view.a20 == (cpu.legacy.a20_enabled != 0))
            {
                let entry = &view.entries[page as usize % TLB_SLOTS];
                if permits(entry) {
                    return prove(entry);
                }
                if entry.checked_tag == tag {
                    return None;
                }
            }
        }
        if !eligible() {
            return None;
        }
        prove(Self::unpaged_fill(
            storage,
            cpu,
            memory,
            mask,
            linear as u32,
        ))
    }

    #[cold]
    #[inline(never)]
    fn unpaged_fill<'a>(
        storage: &'a mut OperandStorage,
        cpu: &CpuState,
        memory: &crate::Memory,
        mask: u32,
        linear: u32,
    ) -> &'a FastEntry {
        let view = if storage.active == 0 {
            Self::allocate(storage, cpu.legacy.a20_enabled != 0, mask, false)
        } else {
            // SAFETY: the vCPU retains this cell, with no other active borrow.
            unsafe { &mut *(storage.active as *mut MachineTlb) }
        };
        view.reconcile(cpu.legacy.a20_enabled != 0, mask, false);
        view.fill(cpu, memory, mask, linear);
        &view.entries[(linear >> 12) as usize % TLB_SLOTS]
    }

    #[inline(always)]
    fn entry<const ROUTED: bool>(
        &self,
        cpu: &CpuState,
        memory: &crate::Memory,
        tlb: Option<&PagedTlb>,
        mask: u32,
        linear: u64,
        size: u8,
        write: bool,
        supervisor: bool,
        reconciled: bool,
    ) -> Option<(u64, u64)> {
        debug_assert!((1..=8).contains(&size));
        if tlb.is_none() {
            return self
                .unpaged_entry::<ROUTED>(cpu, memory, mask, linear, size, write, reconciled);
        }
        if ROUTED
            || linear > u64::from(u32::MAX)
            || (linear & 0xfff) + u64::from(size) > 0x1000
            || view_off()
        {
            return None;
        }
        // A replay retains its saved device transfers after a mapping change.
        if cpu.mmio_parts_len != 0 || (tlb.is_none() && cpu.legacy.cr0 & PAGING != 0) {
            return None;
        }
        // SAFETY: view access is confined to the owning vCPU's thread. No
        // reference escapes this probe, which invokes no backing callbacks.
        let storage = unsafe { &mut *self.inner.get() };
        let paged = tlb.is_some();
        let view = if storage.active == 0 {
            Self::allocate(storage, cpu.legacy.a20_enabled != 0, mask, paged)
        } else {
            // SAFETY: the owner retains the active interpreted or compiled cell.
            unsafe { &mut *(storage.active as *mut MachineTlb) }
        };
        let supervisor = !paged || supervisor;
        if let Some(tlb) = tlb {
            view.reconcile(cpu.legacy.a20_enabled != 0, mask, true);
            // A TLB lane already reconciled the CPU context at begin_lane.
            // Its mutations still require synchronization before each probe.
            if !reconciled
                || view.source != std::ptr::from_ref(tlb) as usize
                || view
                    .sync_signal
                    .as_ref()
                    .is_none_or(|signal| signal.load(Ordering::Relaxed))
            {
                view.sync(cpu, tlb);
            }
        }
        let index = (linear >> 12) as usize % TLB_SLOTS;
        let tag = (linear >> 12) as u32 + 1;
        let permits = |e: &FastEntry| match (supervisor, write) {
            (true, false) => e.read_tag,
            (true, true) => e.write_tag,
            (false, false) => e.user_read_tag,
            (false, true) => e.user_write_tag,
        } == tag;
        if !permits(&view.entries[index]) {
            if view.entries[index].checked_tag == tag {
                return None;
            }
            if let Some(tlb) = tlb {
                view.fill_from(cpu, memory, &tlb.borrow(), linear as u32);
            } else {
                view.fill(cpu, memory, mask, linear as u32);
            }
        }
        let entry = view.entries[index];
        if !permits(&entry) {
            return None;
        }
        // A store beside the page's code may go through the view.
        if write && entry.code_tagged() && entry.near_code(memory, linear, size) {
            return None;
        }
        count_view_hit();
        Some((
            entry.addend.wrapping_add(linear),
            (u64::from(entry.frame) << 12) | (linear & 0xfff),
        ))
    }

    #[inline(always)]
    pub(crate) fn read<const ROUTED: bool, const ORDER: u8>(
        &self,
        cpu: &CpuState,
        memory: &crate::Memory,
        tlb: Option<&PagedTlb>,
        mask: u32,
        linear: u64,
        size: u8,
        supervisor: bool,
        reconciled: bool,
    ) -> Option<u64> {
        self.read_proven::<ROUTED, ORDER>(
            cpu, memory, tlb, mask, linear, size, supervisor, false, reconciled,
        )
        .map(|(value, _)| value)
    }

    #[inline(always)]
    pub(crate) fn read_proven<const ROUTED: bool, const ORDER: u8>(
        &self,
        cpu: &CpuState,
        memory: &crate::Memory,
        tlb: Option<&PagedTlb>,
        mask: u32,
        linear: u64,
        size: u8,
        supervisor: bool,
        write: bool,
        reconciled: bool,
    ) -> Option<(u64, u64)> {
        let (host, bus) = self.entry::<ROUTED>(
            cpu, memory, tlb, mask, linear, size, write, supervisor, reconciled,
        )?;
        let _ordering = crate::interp::ordering::Barrier::<ORDER>::new(
            Some(crate::interp::ordering::Direction::Read),
            false,
        );
        // SAFETY: the synchronized view proves the whole operand lies in a
        // retained backing frame; mappings cannot change during this borrow.
        let value = unsafe { crate::memory::atomic_load_le(host as *const u8, size) };
        #[cfg(test)]
        crate::interp::ordering::EVENTS.with(|events| events.borrow_mut().push("read"));
        Some((value, bus))
    }

    #[inline(always)]
    pub(crate) fn write<const ROUTED: bool, const ORDER: u8>(
        &self,
        cpu: &CpuState,
        memory: &crate::Memory,
        tlb: Option<&PagedTlb>,
        mask: u32,
        linear: u64,
        size: u8,
        value: u64,
        supervisor: bool,
        reconciled: bool,
    ) -> Option<u64> {
        let (host, bus) = self.entry::<ROUTED>(
            cpu, memory, tlb, mask, linear, size, true, supervisor, reconciled,
        )?;
        let _ordering = crate::interp::ordering::Barrier::<ORDER>::new(
            Some(crate::interp::ordering::Direction::Write),
            false,
        );
        // SAFETY: as for read, with a write tag and no registered code.
        unsafe { crate::memory::atomic_store_le(host as *mut u8, value, size) };
        #[cfg(test)]
        crate::interp::ordering::EVENTS.with(|events| events.borrow_mut().push("write"));
        memory.note_write_observed(bus, usize::from(size), memory);
        Some(bus)
    }

    /// A refusal can only select the ordinary access path. It grants no
    /// memory access, so even an unreconciled hint is safe to use here.
    #[inline(always)]
    pub(crate) fn refused(&self, address: u64) -> bool {
        if address > u64::from(u32::MAX) {
            return false;
        }
        // SAFETY: this vCPU alone accesses the retained active cell.
        let storage = unsafe { &*self.inner.get() };
        if storage.active == 0 {
            return false;
        }
        // SAFETY: the owner retains the interpreted or compiled cell.
        let view = unsafe { &*(storage.active as *const MachineTlb) };
        let page = (address >> 12) as u32;
        let entry = &view.entries[page as usize % TLB_SLOTS];
        entry.checked_tag == page + 1 && entry.read_tag == 0
    }

    #[inline(always)]
    pub(crate) fn bus_entry<const ROUTED: bool>(
        &self,
        memory: &crate::Memory,
        bus: u64,
        size: u8,
        write: bool,
    ) -> Option<(u64, u64)> {
        debug_assert!((1..=8).contains(&size));
        if ROUTED
            || bus > u64::from(u32::MAX)
            || (bus & 0xfff) + u64::from(size) > 0x1000
            || view_off()
        {
            return None;
        }
        // SAFETY: as for entry; the vCPU is the view's sole accessor.
        let storage = unsafe { &mut *self.inner.get() };
        let view = if storage.active == 0 {
            Self::allocate(storage, true, u32::MAX, false)
        } else {
            // SAFETY: the owner retains the active interpreted or compiled cell.
            unsafe { &mut *(storage.active as *mut MachineTlb) }
        };
        let index = (bus >> 12) as usize % TLB_SLOTS;
        let tag = (bus >> 12) as u32 + 1;
        if (if write {
            view.entries[index].bus_write_tag
        } else {
            view.entries[index].bus_read_tag
        }) != tag
        {
            // Keep the linear view's key. Only pages whose gated frame
            // equals their linear page receive bus-coordinate tags.
            if view.paged || (view.mask != 0 && view.entries[index].checked_tag == tag) {
                return None;
            }
            // An attached compiled cell starts without an access key.
            if view.mask == 0 {
                view.reconcile(true, u32::MAX, false);
            }
            view.fill_unpaged(view.a20, memory, view.mask, bus as u32);
        }
        let e = view.entries[index];
        if (if write {
            e.bus_write_tag
        } else {
            e.bus_read_tag
        }) != tag
            || (write && e.code_tagged())
        {
            return None;
        }
        count_view_hit();
        // A bus tag proves this page maps to its own bus frame.
        count_operand_lane(OperandViewLane::Bus);
        Some((e.addend.wrapping_add(bus), bus))
    }

    #[inline(always)]
    pub(crate) fn read_bus<const ROUTED: bool>(
        &self,
        memory: &crate::Memory,
        bus: u64,
        size: u8,
    ) -> Option<u64> {
        let (host, _) = self.bus_entry::<ROUTED>(memory, bus, size, false)?;
        // SAFETY: the synchronized identity view covers the whole operand.
        Some(unsafe { crate::memory::atomic_load_le(host as *const u8, size) })
    }

    #[inline(always)]
    pub(crate) fn write_bus<const ROUTED: bool>(
        &self,
        provider: &impl crate::memory::InterpreterMemory,
        bus: u64,
        value: u64,
        size: u8,
    ) -> Option<()> {
        let memory = provider.normal();
        let (host, bus) = self.bus_entry::<ROUTED>(memory, bus, size, true)?;
        // SAFETY: the identity view grants the whole operand a RAM write.
        unsafe { crate::memory::atomic_store_le(host as *mut u8, value, size) };
        memory.note_write_observed(bus, usize::from(size), provider);
        Some(())
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static VIEW_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static VIEW_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static VIEW_ALLOCATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
#[inline(always)]
fn view_off() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        VIEW_OFF.with(std::cell::Cell::get)
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        false
    }
}
#[inline(always)]
fn count_view_hit() {
    #[cfg(any(test, feature = "test-hooks"))]
    VIEW_HITS.with(|n| n.set(n.get() + 1));
    #[cfg(any(test, feature = "test-hooks"))]
    crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::OperandView);
}
/// Interpreter view allocations on this thread, for unused-view witnesses.
#[cfg(any(test, feature = "test-hooks"))]
pub fn operand_view_allocations_for_test() -> u64 {
    VIEW_ALLOCATIONS.with(std::cell::Cell::get)
}

/// Run the interpreter with view probes disabled, on the calling thread only.
#[cfg(any(test, feature = "test-hooks"))]
pub fn without_operand_view_for_test<R>(run: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            VIEW_OFF.with(|off| off.set(self.0));
        }
    }
    let _restore = Restore(VIEW_OFF.with(|off| off.replace(true)));
    run()
}
/// Set whether view probes are disabled on the calling thread; the previous
/// setting (the reference mode's scope, `vm::legacy::reference`).
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn replace_operand_view_off(off: bool) -> bool {
    VIEW_OFF.with(|cell| cell.replace(off))
}
/// Successful interpreter view probes on the calling thread.
#[cfg(any(test, feature = "test-hooks"))]
pub fn operand_view_hits_for_test() -> u64 {
    VIEW_HITS.with(std::cell::Cell::get)
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub enum OperandViewLane {
    Bus,
    Unpaged,
    Lazy,
    Fast,
    Tlb,
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static VIEW_LANES: std::cell::Cell<[u64; 5]> = const { std::cell::Cell::new([0; 5]) };
}

#[inline(always)]
pub(crate) fn count_operand_lane(lane: OperandViewLane) {
    #[cfg(any(test, feature = "test-hooks"))]
    VIEW_LANES.with(|counts| {
        let mut values = counts.get();
        values[lane as usize] += 1;
        counts.set(values);
    });
    #[cfg(not(any(test, feature = "test-hooks")))]
    let _ = lane;
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn operand_view_lane_hits_for_test(lane: OperandViewLane) -> u64 {
    VIEW_LANES.with(|counts| counts.get()[lane as usize])
}

/// Whether a J1 compiled block lowers this op itself.
pub fn lowered_op(op: &IrOp) -> bool {
    crate::interp::legacy::machine_jit::lowered_op(op)
}

/// The string helper's shape for a lowered string op (xj-to9.76), or `None`.
pub fn string_meta(op: &IrOp) -> Option<u64> {
    crate::interp::legacy::machine_jit::string_meta(op)
}

/// Whether a J1 compiled block completes this instruction itself, given its ops
/// after the `InsnStart` marker. Every other instruction is an unconditional
/// defer at its start.
pub fn lowered_instruction(ops: &[IrOp]) -> bool {
    crate::interp::legacy::machine_jit::lowered_instruction(ops)
}

/// [`lowered_instruction`] for an instruction of a real-mode Direct block
/// (decision-34 §3, J5d; [`direct_block`]), on the Shared walk
/// ([`shared_walk`]) or the ordinary one (J5b).
pub fn lowered_direct_instruction(ops: &[IrOp], shared: bool) -> bool {
    crate::interp::legacy::machine_jit::lowered_direct_instruction(ops, shared)
}

/// Decision-40: the SS singleton's complete, commit-last instruction body.
pub fn ss_load_instruction(ops: &[IrOp], context: crate::MachineContext) -> bool {
    crate::interp::legacy::machine_jit::ss_load_instruction(ops, context)
}

/// Whether a real-mode Direct block takes the Shared walk (its lift ends it
/// in the walk marker) rather than the ordinary one.
pub fn shared_walk(ir: &crate::ir::IrBlock) -> bool {
    crate::interp::legacy::machine_jit::shared_walk(ir)
}

/// Decision-34 §7: the block class and regime that preserve load identity.
pub fn stable_load_context(context: crate::MachineContext) -> bool {
    crate::interp::legacy::machine_jit::stable_load_context(context)
}

/// Whether this instruction holds a MOV/POP data-segment load, excluding
/// far-pointer forms (decision-34 §7).
pub fn plain_segment_load(ops: &[IrOp]) -> bool {
    crate::interp::legacy::machine_jit::plain_segment_load(ops)
}

/// Whether a Machine block is a real-mode Direct block (decision-34 §2,
/// J5d), whose instructions [`lowered_direct_instruction`] classifies.
pub fn direct_block(ir: &crate::ir::IrBlock) -> bool {
    crate::interp::legacy::machine_jit::direct_block(ir)
}

/// Whether a Machine block is an unpaged Checked block, big real or V86
/// (decision-34 §2, J5e), whose instructions
/// [`lowered_checked_instruction`] classifies.
pub fn checked_block(ir: &crate::ir::IrBlock) -> bool {
    crate::interp::legacy::machine_jit::checked_block(ir)
}

/// [`lowered_instruction`] for an instruction of an unpaged Checked block
/// (decision-34 §3, J5e; [`checked_block`]); `v86` selects the V86 rule.
pub fn lowered_checked_instruction(ops: &[IrOp], v86: bool) -> bool {
    crate::interp::legacy::machine_jit::lowered_checked_instruction(ops, v86)
}

/// Whether a Machine block is a protected-mode Segmented block (decision-34
/// §2, J5a), whose instructions [`lowered_segmented_instruction`]
/// classifies.
pub fn segmented_block(ir: &crate::ir::IrBlock) -> bool {
    crate::interp::legacy::machine_jit::segmented_block(ir)
}

/// [`lowered_instruction`] for an instruction of a protected-mode Segmented
/// block (decision-34 §3, J5a; [`segmented_block`]).
pub fn lowered_segmented_instruction(ops: &[IrOp]) -> bool {
    crate::interp::legacy::machine_jit::lowered_segmented_instruction(ops)
}

/// The constants of a baked segment proof (decision-34 §3, J5a): the
/// inclusive lowest offset an operand may start at (`u64::MAX` when the
/// cached rights refuse the access), the inclusive highest offset it may
/// end at, and the base. A Segmented unit bakes only its CS proof, which
/// the unit's key names (`MachineBlockKey::code_segment`).
pub fn segment_proof(proof: &crate::legacy::SegmentAccessProof) -> (u64, u32, u32) {
    proof.parts()
}

/// The IR a compiled unit of a real-mode Direct block lowers (decision-34,
/// J5d): the block with each instruction's flag writes after its store.
pub fn direct_unit_ir(ir: &crate::ir::IrBlock) -> crate::ir::IrBlock {
    crate::interp::legacy::machine_jit::direct_unit_ir(ir)
}

/// How a Machine block's last instruction transfers (decision-31 §3), for
/// its lowering: a near CALL pushes the shadow return ring, a near RET
/// predicts through it. The ring only gates a chain, so this bears on cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MachineExit {
    /// Any other last instruction.
    Plain,
    /// A near CALL that pushes this return address.
    Call(u64),
    /// A near RET, with or without imm16: the last `Jump` is to a temp and
    /// the block's `IrBlock::link_exit` flag holds. The flag, recorded when
    /// the block is published, holds for a direct exit or a near RET, so with
    /// an indirect jump it names a near RET.
    Return,
}

/// The last instruction's transfer kind of a Machine block.
pub fn machine_exit(ir: &crate::ir::IrBlock) -> MachineExit {
    use crate::ir::Val;
    let start = ir
        .ops
        .iter()
        .rposition(|op| matches!(op, IrOp::InsnStart { .. }))
        .unwrap_or(0);
    let last = &ir.ops[start..];
    let Some(IrOp::Jump { target }) = last
        .iter()
        .rev()
        .find(|op| !matches!(op, IrOp::Legacy(crate::legacy::LegacyOp::SharedWalk)))
    else {
        return MachineExit::Plain;
    };
    // A near CALL (`lift::legacy`, `push_value` then `Jump`): the return
    // address is the next instruction's offset in the operand size, and
    // ESP is written.
    let end = ir.guest_start.wrapping_add(u64::from(ir.guest_len));
    let sp = last.iter().any(|op| {
        matches!(
            op,
            IrOp::WriteReg {
                reg: crate::Reg::Rsp,
                ..
            }
        )
    });
    let pushed = last.iter().find_map(|op| match op {
        IrOp::Store {
            src: Val::Imm(value),
            ..
        } if *value == end & 0xffff_ffff || *value == end & 0xffff => Some(*value),
        _ => None,
    });
    match (target, pushed) {
        (_, Some(value)) if sp => MachineExit::Call(value),
        (Val::Temp(_), _) if ir.link_exit => MachineExit::Return,
        _ => MachineExit::Plain,
    }
}

/// The helpers' baked access configuration: the model's physical mask, the
/// run's host-fault routing and its memory-consistency tier.
pub fn access_config(physical_mask: u32, routed: bool, order: u8) -> u64 {
    u64::from(physical_mask) | (u64::from(routed) << 32) | (u64::from(order) << 33)
}

/// The configuration a background Machine request compiles with
/// (decision-30 §2): the context's physical mask, no host-fault routing
/// (production requests come only from VMs without it) and `order`.
pub fn request_config(context: &crate::legacy::MachineContext, order: u8) -> u64 {
    access_config(
        crate::legacy::physical_mask(context.generation),
        false,
        order,
    )
}

fn split(config: u64) -> (u32, bool, u8) {
    (
        config as u32,
        config & (1 << 32) != 0,
        (config >> 33) as u8 & 3,
    )
}

/// Machine load helper: [`ACCESS_DONE`] with the value in `MemCtx::machine_value`,
/// or [`ACCESS_DEFER`].
///
/// # Safety
/// `cpu` and `mem` are the live `CpuState` and `MemCtx` of a Machine compiled
/// call, whose `mem_self` names the run's `Memory`.
pub unsafe extern "C" fn machine_load(
    cpu: *mut u8,
    mem: *mut u8,
    addr: u64,
    size: u64,
    config: u64,
    _time_enabled: u64,
) -> u64 {
    // SAFETY: the compiled-block ABI supplies these live, per-vCPU pointers.
    let (cpu, ctx) = unsafe { (&mut *(cpu as *mut CpuState), &mut *(mem as *mut MemCtx)) };
    // SAFETY: `for_memory` retains the Memory for the whole compiled call.
    let memory = unsafe { &*(ctx.mem_self as *const crate::Memory) };
    let (mask, routed, order) = split(config);
    // In: the instruction's IP, which the compiled block stored there.
    let ip = ctx.machine_value;
    match checked_access(
        ctx, cpu, memory, mask, routed, order, addr, size, None, ip, true,
    ) {
        crate::interp::legacy::machine_jit::Access::Done(value) => {
            ctx.machine_value = value;
            fill(ctx, cpu, memory, mask, routed, addr, size);
            ACCESS_DONE
        }
        crate::interp::legacy::machine_jit::Access::Served(value) => {
            ctx.machine_value = value;
            ACCESS_DONE
        }
        crate::interp::legacy::machine_jit::Access::Defer => ACCESS_DEFER,
    }
}

/// Machine store helper: [`ACCESS_DONE`], [`ACCESS_STOP`] or [`ACCESS_DEFER`].
///
/// # Safety
/// As [`machine_load`].
pub unsafe extern "C" fn machine_store(
    cpu: *mut u8,
    mem: *mut u8,
    addr: u64,
    size: u64,
    value: u64,
    config: u64,
    _time_enabled: u64,
) -> u64 {
    // SAFETY: the compiled-block ABI supplies these live, per-vCPU pointers.
    let (cpu, ctx) = unsafe { (&mut *(cpu as *mut CpuState), &mut *(mem as *mut MemCtx)) };
    // SAFETY: `for_memory` retains the Memory for the whole compiled call.
    let memory = unsafe { &*(ctx.mem_self as *const crate::Memory) };
    let (mask, routed, order) = split(config);
    // In: the instruction's IP, which the compiled block stored there.
    let ip = ctx.machine_value;
    match checked_access(
        ctx,
        cpu,
        memory,
        mask,
        routed,
        order,
        addr,
        size,
        Some(value),
        ip,
        true,
    ) {
        crate::interp::legacy::machine_jit::Access::Done(_) => {
            fill(ctx, cpu, memory, mask, routed, addr, size);
            stop_or_done(ctx)
        }
        crate::interp::legacy::machine_jit::Access::Served(_) => stop_or_done(ctx),
        crate::interp::legacy::machine_jit::Access::Defer => ACCESS_DEFER,
    }
}

/// A completed store: [`ACCESS_STOP`] when the vCPU's dispatch word is set,
/// else [`ACCESS_DONE`].
#[inline(always)]
fn stop_or_done(ctx: &MemCtx) -> u64 {
    // SAFETY: never null; a Machine run points it at its exit word.
    let word = unsafe { &*(ctx.dispatch_word_ptr as *const AtomicU64) };
    if word.load(Ordering::Relaxed) != 0 {
        ACCESS_STOP
    } else {
        ACCESS_DONE
    }
}

/// The helpers' checked access: unpaged, J1's; paged, the decision-32 §3
/// miss helper, which completes an access only from an existing TLB
/// translation and otherwise defers without walking.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn checked_access(
    ctx: &MemCtx,
    cpu: &mut CpuState,
    memory: &crate::Memory,
    mask: u32,
    routed: bool,
    order: u8,
    addr: u64,
    size: u64,
    store: Option<u64>,
    ip: u64,
    devices: bool,
) -> crate::interp::legacy::machine_jit::Access {
    if cpu.legacy.cr0 & PAGING == 0 {
        return crate::interp::legacy::machine_jit::access(
            cpu, memory, mask, routed, order, addr, size as u8, store, ip, None, devices,
        );
    }
    if ctx.ret_stack == 0 {
        return crate::interp::legacy::machine_jit::Access::Defer;
    }
    // SAFETY: a Machine run points `ret_stack` at its vCPU's view, whose
    // `sync` named the live TLB at this compiled entry.
    let source = unsafe { (*(ctx.ret_stack as *const MachineTlb)).source };
    if source == 0 {
        return crate::interp::legacy::machine_jit::Access::Defer;
    }
    // SAFETY: as above; the paging state outlives the compiled call.
    let tlb = unsafe { &*(source as *const PagedTlb) };
    crate::interp::legacy::machine_jit::paged_access(
        cpu, memory, tlb, routed, order, addr, size as u8, store, ip, devices,
    )
}

/// String operands use plain RAM only; all other accesses belong to the walk.
/// Keep this screening out of the ordinary load and store helper.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn string_access(
    ctx: &MemCtx,
    cpu: &mut CpuState,
    memory: &crate::Memory,
    mask: u32,
    routed: bool,
    order: u8,
    addr: u64,
    size: u64,
    store: Option<u64>,
    ip: u64,
) -> crate::interp::legacy::machine_jit::Access {
    let physical = if cpu.legacy.cr0 & PAGING == 0 {
        Some(crate::legacy::physical_span(cpu, mask, addr, size as u8))
    } else if ctx.ret_stack == 0 {
        None
    } else {
        // SAFETY: this compiled run retains the vCPU's view and paging TLB.
        let source = unsafe { (*(ctx.ret_stack as *const MachineTlb)).source };
        if source == 0 {
            None
        } else {
            // SAFETY: sync retained this TLB for the compiled call.
            let tlb = unsafe { &*(source as *const PagedTlb) };
            crate::interp::legacy::paging::compiled_translation(
                cpu,
                &tlb.borrow(),
                addr,
                size as u8,
                store.is_some(),
            )
            .map(|physical| {
                crate::legacy::physical_span(cpu, u32::MAX, u64::from(physical), size as u8)
            })
        }
    };
    if let Some((physical, part)) = physical {
        if part != size as u8 || memory.region_kind(physical, part) != Ok(crate::RegionKind::Ram) {
            crate::interp::legacy::machine_jit::note_device_defer();
            return crate::interp::legacy::machine_jit::Access::Defer;
        }
    }
    checked_access(
        ctx, cpu, memory, mask, routed, order, addr, size, store, ip, false,
    )
}

/// CR0.PG (SDM Vol 3A §2.5).
const PAGING: u32 = 1 << 31;

/// After a helper access inside one page, fill that page's slot of the view,
/// when the run has one and its accesses are inlined (no host-fault routing).
#[inline(always)]
fn fill(
    ctx: &MemCtx,
    cpu: &CpuState,
    memory: &crate::Memory,
    mask: u32,
    routed: bool,
    addr: u64,
    size: u64,
) {
    if ctx.ret_stack == 0 || routed || (addr & 0xfff) + size > 0x1000 {
        return;
    }
    // SAFETY: a Machine run points `ret_stack` at its vCPU's view, which
    // nothing else touches during the compiled call.
    let tlb = unsafe { &mut *(ctx.ret_stack as *mut MachineTlb) };
    if cpu.legacy.cr0 & PAGING == 0 {
        tlb.fill(cpu, memory, mask, addr as u32);
    } else {
        tlb.fill_paged(cpu, memory, addr as u32);
    }
}

/// Machine store barrier (decision-30 §4): an inline store wrote a page whose
/// code tag is set, or some page is watched. Reports the bytes as the
/// interpreter's write does (`Memory::note_write`: alias expansion, the
/// store-site absorb of live fields, watched pages), then [`ACCESS_STOP`] when
/// the vCPU's dispatch word is set, else [`ACCESS_DONE`].
///
/// # Safety
/// As [`machine_load`].
pub unsafe extern "C" fn machine_note(
    _cpu: *mut u8,
    mem: *mut u8,
    physical: u64,
    size: u64,
    _time_enabled: u64,
) -> u64 {
    // SAFETY: the compiled-block ABI supplies these live, per-vCPU pointers.
    let ctx = unsafe { &*(mem as *const MemCtx) };
    // SAFETY: `for_memory` retains the Memory for the whole compiled call.
    let memory = unsafe { &*(ctx.mem_self as *const crate::Memory) };
    memory.note_write(physical, size as usize);
    // SAFETY: never null; a Machine run points it at its exit word.
    let word = unsafe { &*(ctx.dispatch_word_ptr as *const AtomicU64) };
    if word.load(Ordering::Relaxed) != 0 {
        ACCESS_STOP
    } else {
        ACCESS_DONE
    }
}

/// Machine port helper (xj-to9.79): a compiled IN or OUT whose privilege
/// test passed. `meta` holds the size in bits 0-7 and, for OUT, bit 8.
/// [`ACCESS_DONE`] with an IN's value in `MemCtx::machine_value` when a
/// device served in process answered with no effect
/// (`vm::device::in_block_port`), else [`ACCESS_DEFER`]: the interpreter's
/// re-execution issues the `Exit::PortIo`.
///
/// # Safety
/// As [`machine_load`].
pub unsafe extern "C" fn machine_port(
    _cpu: *mut u8,
    mem: *mut u8,
    port: u64,
    value: u64,
    meta: u64,
    _time_enabled: u64,
) -> u64 {
    // SAFETY: the compiled-block ABI supplies this live, per-vCPU pointer.
    let ctx = unsafe { &mut *(mem as *mut MemCtx) };
    // In: the instruction's IP, which the compiled block stored there.
    let ip = ctx.machine_value;
    match crate::vm::device::in_block_port(ip, meta & 0x100 != 0, port as u16, meta as u8, value) {
        Some(answer) => {
            ctx.machine_value = answer;
            ACCESS_DONE
        }
        None => {
            crate::interp::legacy::machine_jit::note_device_defer();
            ACCESS_DEFER
        }
    }
}

/// [`machine_segment`]'s `meta`: a Flat32 block's load (bit 8), whose DS
/// or ES must stay flat; the segment (`legacy::SegmentId`) in bits 0-7.
pub const SEGMENT_FLAT: u64 = 1 << 8;

/// Machine segment-load helper (decision-34 §5, J5b): the DS, ES, FS or GS
/// load of protected-mode code to the selector `value`, as the interpreter
/// performs it (`machine_jit::segment_load`), in a form that writes nothing
/// unless it completes. [`ACCESS_DONE`] with the selector and cache
/// written, else [`ACCESS_DEFER`]: the interpreter's re-execution raises the
/// fault, walks or sets the accessed bit. With paging on, the descriptor is
/// read only through the TLB the view was synced with at this entry.
///
/// # Safety
/// As [`machine_load`]; `MemCtx::ret_stack` names the vCPU's compiled view,
/// retained by its compiled state allocation for the whole call.
#[inline(always)]
pub unsafe extern "C" fn machine_segment(
    cpu: *mut u8,
    mem: *mut u8,
    meta: u64,
    value: u64,
    config: u64,
    _time_enabled: u64,
) -> u64 {
    // SAFETY: this entry forwards the compiled helper's pointer contract.
    unsafe { machine_segment_impl::<false, false>(cpu, mem, meta, value, config) }
}

#[inline(always)]
unsafe fn machine_segment_impl<const PAGED: bool, const STACK: bool>(
    cpu: *mut u8,
    mem: *mut u8,
    meta: u64,
    value: u64,
    config: u64,
) -> u64 {
    use crate::legacy::SegmentId;
    // SAFETY: the compiled-block ABI supplies these live, per-vCPU pointers.
    let (cpu, ctx) = unsafe { (&mut *(cpu as *mut CpuState), &*(mem as *const MemCtx)) };
    // SAFETY: `for_memory` retains the Memory for the whole compiled call.
    let memory = unsafe { &*(ctx.mem_self as *const crate::Memory) };
    let (mask, routed, order) = split(config);
    let segment = if STACK {
        SegmentId::Ss
    } else {
        match meta as u8 {
            1 => SegmentId::Ds,
            2 => SegmentId::Es,
            4 => SegmentId::Fs,
            _ => SegmentId::Gs,
        }
    };
    let tlb = if cpu.legacy.cr0 & PAGING == 0 {
        None
    } else {
        if ctx.ret_stack == 0 {
            return ACCESS_DEFER;
        }
        // SAFETY: a Machine run points `ret_stack` at its vCPU's view, whose
        // `sync` named the live TLB at this compiled entry.
        let source = unsafe { (*(ctx.ret_stack as *const MachineTlb)).source };
        if source == 0 {
            return ACCESS_DEFER;
        }
        // SAFETY: as above; the paging state outlives the compiled call.
        Some(unsafe { &*(source as *const PagedTlb) })
    };
    // A descriptor page the view holds is read from it: the view is a
    // subset of the TLB and of the RAM and ROM regions (decision-32 §3),
    // and its supervisor read tag is what an implicit supervisor read needs
    // at any CPL. Any other is read once by `system_read`, and its page
    // filled.
    let read = |cpu: &mut CpuState, linear: u32| {
        if ctx.ret_stack != 0 && (linear & 0xfff) <= 0x1000 - 4 {
            // SAFETY: a Machine run points `ret_stack` at its vCPU's view,
            // which nothing else touches during the compiled call.
            let view = unsafe { &*(ctx.ret_stack as *const MachineTlb) };
            let page = linear >> 12;
            let entry = &view.entries[page as usize % TLB_SLOTS];
            if entry.read_tag == page + 1 {
                let host = entry.addend.wrapping_add(u64::from(linear));
                // SAFETY: a valid slot names a mapped RAM or ROM frame of
                // the run's memory, which outlives the compiled call, and
                // the doubleword lies inside its page.
                return Some(u32::from_le(unsafe {
                    std::ptr::read_unaligned(host as *const u32)
                }));
            }
        }
        let value = crate::interp::legacy::machine_jit::system_read(
            cpu, memory, tlb, mask, routed, order, linear,
        )?;
        fill(ctx, cpu, memory, mask, routed, u64::from(linear), 4);
        Some(value)
    };
    let loaded = if PAGED || STACK && tlb.is_some() {
        crate::interp::legacy::machine_jit::segment_load_observed(
            cpu,
            segment,
            value as u16,
            meta & SEGMENT_FLAT != 0,
            read,
            |cpu, segment, new| {
                tlb.unwrap()
                    .borrow_mut()
                    .segments
                    .loaded(segment as usize, new, cpu.legacy.cpl);
            },
        )
    } else {
        crate::interp::legacy::machine_jit::segment_load(
            cpu,
            segment,
            value as u16,
            meta & SEGMENT_FLAT != 0,
            read,
        )
    };
    if loaded {
        ACCESS_DONE
    } else {
        ACCESS_DEFER
    }
}

/// Protected SS load, separately specialized so data helpers keep their checks.
///
/// # Safety
/// As [`machine_segment`].
pub unsafe extern "C" fn machine_stack_segment(
    cpu: *mut u8,
    mem: *mut u8,
    meta: u64,
    value: u64,
    config: u64,
    _time_enabled: u64,
) -> u64 {
    // SAFETY: this entry forwards the compiled helper's pointer contract.
    unsafe { machine_segment_impl::<false, true>(cpu, mem, meta, value, config) }
}

/// Paged segment-load entry: update only the cache contribution that changed.
///
/// # Safety
/// As [`machine_segment`]; this entry is used only with paging enabled.
pub unsafe extern "C" fn machine_segment_paged(
    cpu: *mut u8,
    mem: *mut u8,
    meta: u64,
    value: u64,
    config: u64,
    time_enabled: u64,
) -> u64 {
    let _ = time_enabled;
    // SAFETY: this entry forwards the compiled helper's pointer contract.
    unsafe { machine_segment_impl::<true, false>(cpu, mem, meta, value, config) }
}

/// Machine PUSHF helper (xj-to9.79): the image the interpreter pushes
/// (`machine_jit::pushf_image`).
///
/// # Safety
/// As [`machine_load`].
pub unsafe extern "C" fn machine_pushf(cpu: *mut u8, _mem: *mut u8, _time_enabled: u64) -> u64 {
    // SAFETY: the compiled-block ABI supplies this live, per-vCPU pointer.
    let cpu = unsafe { &*(cpu as *const CpuState) };
    u64::from(crate::interp::legacy::machine_jit::pushf_image(cpu))
}

/// Machine POPF helper (xj-to9.79): load `image`, the `size`-byte stack
/// value a compiled POPF read, as the interpreter does
/// (`machine_jit::popf`). Returns 0, or [`BOUNDARY`] with the outcome bits.
///
/// # Safety
/// As [`machine_load`].
pub unsafe extern "C" fn machine_popf(
    cpu: *mut u8,
    _mem: *mut u8,
    image: u64,
    size: u64,
    _time_enabled: u64,
) -> u64 {
    // SAFETY: the compiled-block ABI supplies this live, per-vCPU pointer.
    let cpu = unsafe { &mut *(cpu as *mut CpuState) };
    crate::interp::legacy::machine_jit::popf(cpu, image as u32, size as u8)
}

/// Machine string helper: the MOVS, STOS, LODS, CMPS or SCAS of a string
/// singleton (`machine_jit::string_meta` gives `meta`), element by element as
/// the interpreter runs it (`interp::legacy`, `L::String`; SDM Vol 2B §4.3
/// MOVS/STOS/SCAS/REP, Vol 2A §3.3 CMPS/LODS): a REP is interruptible between
/// iterations with ESI, EDI and ECX updated per iteration, so the helper may
/// stop at any element boundary, and the interpreter's walk counts one step
/// per element and retires the instruction at its last.
///
/// It runs up to `MachineTlb::budget` steps. Each element whose source and
/// destination pages the view holds as plain RAM (no code tag, no watched
/// page, a write right) joins a run of elements bounded by both pages' ends,
/// the count and the budget, done as one host copy, fill or load; any other
/// element goes through the checked access (`checked_access`), which defers
/// a TLB miss, a missing right, a clean page's first write, a page crossing,
/// a device and the 4 GiB end, before any effect. A store the walk's write
/// reports into a code page, or any other notice in the dispatch word, ends
/// the string after that element.
///
/// Writes the steps and the `STRING_*` bits to `MemCtx::machine_ordinal` and
/// returns 1 when the instruction completed, else 0.
///
/// # Safety
/// As [`machine_load`]; `MemCtx::ret_stack` names the vCPU's compiled view,
/// retained by its compiled state allocation for the whole call.
pub unsafe extern "C" fn machine_string(
    cpu: *mut u8,
    mem: *mut u8,
    meta: u64,
    config: u64,
    _time_enabled: u64,
) -> u64 {
    // SAFETY: the compiled-block ABI supplies these live, per-vCPU pointers.
    let (cpu, ctx) = unsafe { (&mut *(cpu as *mut CpuState), &mut *(mem as *mut MemCtx)) };
    // SAFETY: `for_memory` retains the Memory for the whole compiled call.
    let memory = unsafe { &*(ctx.mem_self as *const crate::Memory) };
    // SAFETY: the Machine call retains this vCPU's view for the whole run.
    let run = unsafe { &mut *crate::vm::compiled_string_state(ctx.ret_stack as *mut MachineTlb) };
    run.ctx = ctx as *mut MemCtx as usize;
    run.before = cpu.flags;
    run.cursor = [cpu.gpr[1], cpu.gpr[6], cpu.gpr[7], cpu.gpr[0]];
    let ordinal = string(ctx, cpu, memory, meta, config);
    ctx.machine_ordinal = ordinal;
    u64::from(ordinal & STRING_RETIRED != 0)
}

/// STOS and LODS in `machine_string`'s `meta` (MOVS is 0).
const STRING_STOS: u64 = 1;
const STRING_LODS: u64 = 2;

/// What one element through the checked access did.
enum Element {
    Done,
    Defer,
}

#[inline(never)]
fn string(ctx: &MemCtx, cpu: &mut CpuState, memory: &crate::Memory, meta: u64, config: u64) -> u64 {
    use crate::interp::legacy::machine_jit::{string_address, string_compare, Access};
    use crate::legacy::SegmentId;
    let kind = meta & 7;
    let elem = (meta >> 8) as u8;
    let rep = (meta >> 16) & 3;
    let width = if meta & (1 << 18) != 0 { 2 } else { 4 };
    let source = match (meta >> 19) & 7 {
        0 => SegmentId::Cs,
        1 => SegmentId::Ds,
        2 => SegmentId::Es,
        3 => SegmentId::Ss,
        4 => SegmentId::Fs,
        _ => SegmentId::Gs,
    };
    let segmented = meta & (1 << 22) != 0;
    if kind < 3 && width == 4 && !segmented && !matches!(source, SegmentId::Fs | SegmentId::Gs) {
        return flat_string(ctx, cpu, memory, meta, config);
    }
    let (mask, routed, order) = split(config);
    // SAFETY: the run retains the per-vCPU view and dispatch word.
    let (budget, word) = unsafe {
        (
            (*(ctx.ret_stack as *const MachineTlb)).budget,
            &*(ctx.dispatch_word_ptr as *const AtomicU64),
        )
    };
    let index_mask = if width == 2 { 0xffff } else { 0xffff_ffff };
    let reads_source = matches!(kind, 0 | 2 | 3);
    let has_target = kind != STRING_LODS;
    let writes = matches!(kind, 0 | 1);
    let mut steps = 0;
    loop {
        let count = cpu.gpr[1] & index_mask;
        if rep != 0 && count == 0 {
            return 1 | STRING_RETIRED;
        }
        if steps == budget || (steps != 0 && word.load(Ordering::Relaxed) != 0) {
            return steps;
        }
        let si = cpu.gpr[6] & index_mask;
        let di = cpu.gpr[7] & index_mask;
        // SDM Vol 2B §4.3 MOVS/SCAS/REP, Vol 2A §3.3 CMPS: source before destination;
        // commit the indices, count and comparison only after both accesses.
        let lhs = if reads_source {
            let Some(addr) = string_address(cpu, segmented, source, si, elem, false) else {
                return steps | STRING_DEFER;
            };
            match string_access(
                ctx,
                cpu,
                memory,
                mask,
                routed,
                order,
                addr,
                u64::from(elem),
                None,
                ctx.machine_value,
            ) {
                Access::Done(value) => {
                    fill(ctx, cpu, memory, mask, routed, addr, u64::from(elem));
                    value
                }
                _ => return steps | STRING_DEFER,
            }
        } else {
            cpu.gpr[0]
        };
        if has_target {
            let Some(addr) = string_address(cpu, segmented, SegmentId::Es, di, elem, writes) else {
                return steps | STRING_DEFER;
            };
            match string_access(
                ctx,
                cpu,
                memory,
                mask,
                routed,
                order,
                addr,
                u64::from(elem),
                writes.then_some(lhs),
                ctx.machine_value,
            ) {
                Access::Done(rhs) => {
                    fill(ctx, cpu, memory, mask, routed, addr, u64::from(elem));
                    if !writes {
                        string_compare(cpu, lhs, rhs, elem);
                    }
                }
                _ => return steps | STRING_DEFER,
            }
        } else {
            cpu.write_gpr(0, lhs, elem);
        }
        let delta = if cpu.flags.df {
            0u64.wrapping_sub(u64::from(elem))
        } else {
            u64::from(elem)
        };
        if reads_source {
            cpu.write_gpr(6, si.wrapping_add(delta), width);
        }
        if has_target {
            cpu.write_gpr(7, di.wrapping_add(delta), width);
        }
        steps += 1;
        if rep == 0 {
            return steps | STRING_RETIRED;
        }
        cpu.write_gpr(1, count - 1, width);
        if count == 1 || (rep == 2 && !cpu.flags.zf) || (rep == 3 && cpu.flags.zf) {
            return steps | STRING_RETIRED;
        }
    }
}

#[inline(never)]
fn flat_string(
    ctx: &MemCtx,
    cpu: &mut CpuState,
    memory: &crate::Memory,
    meta: u64,
    config: u64,
) -> u64 {
    let (mask, routed, order) = split(config);
    let kind = meta & 3;
    let elem = (meta >> 8) as u8;
    let rep = meta & (1 << 16) != 0;
    // In: the instruction's IP, which the compiled block stored there.
    let ip = ctx.machine_value;
    // SAFETY: a compiling Machine run points `ret_stack` at its vCPU's view;
    // a copy of the field, no reference kept across the accesses below.
    let budget = unsafe { (*(ctx.ret_stack as *const MachineTlb)).budget };
    // Both initial and chained string entries receive their remaining steps.
    debug_assert!(budget != 0, "a string unit entered without a budget");
    if budget == 0 {
        return STRING_DEFER;
    }
    // SAFETY: never null; a Machine run points it at its exit word.
    let word = unsafe { &*(ctx.dispatch_word_ptr as *const AtomicU64) };
    let back = cpu.flags.df;
    let mut steps = 0u64;
    loop {
        let count = cpu.gpr[1] & 0xffff_ffff;
        if rep && count == 0 {
            // SDM Vol 2B REP: ECX = 0 performs no iteration. Only the
            // first step can see it: the last element retires the string.
            debug_assert_eq!(steps, 0);
            return 1 | STRING_RETIRED;
        }
        // A boundary between iterations: the budget, and a notice the walk's
        // commit test would stop at (`BlockPass::commit`): a store of the
        // last element into code (`Memory::note_write` sets the word before
        // it returns), or a request another thread posted.
        if steps == budget || (steps != 0 && word.load(Ordering::Relaxed) != 0) {
            return steps;
        }
        let left = if rep { count.min(budget - steps) } else { 1 };
        let done = match run(ctx, cpu, memory, routed, order, kind, elem, left) {
            0 => match element(ctx, cpu, memory, mask, routed, order, kind, elem, ip) {
                Element::Done => 1,
                Element::Defer => return steps | STRING_DEFER,
            },
            done => done,
        };
        steps += done;
        // SDM Vol 2B MOVS: ESI and EDI move by the element size, down with
        // DF = 1; with a 32-bit address size the registers are ESI and EDI.
        let delta = (u64::from(elem) * done) as u32;
        let step = |index: u64| {
            let index = index as u32;
            u64::from(if back {
                index.wrapping_sub(delta)
            } else {
                index.wrapping_add(delta)
            })
        };
        if kind != STRING_STOS {
            let si = step(cpu.gpr[6]);
            cpu.write_gpr(6, si, 4);
        }
        if kind != STRING_LODS {
            let di = step(cpu.gpr[7]);
            cpu.write_gpr(7, di, 4);
        }
        if !rep {
            return steps | STRING_RETIRED;
        }
        cpu.write_gpr(1, count - done, 4);
        if count == done {
            return steps | STRING_RETIRED;
        }
    }
}

/// One element through the checked access (`checked_access`), without the
/// in-block device path: the interpreter's re-execution of a deferred
/// element issues the exit. The 4 GiB end of a flat segment defers too
/// (`interp::legacy::flat32_address`; SDM Vol 3A §6.3), so the
/// interpreter raises the #GP or #SS. A source read changes nothing a defer
/// must undo; the store is the element's only effect.
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn element(
    ctx: &MemCtx,
    cpu: &mut CpuState,
    memory: &crate::Memory,
    mask: u32,
    routed: bool,
    order: u8,
    kind: u64,
    elem: u8,
    ip: u64,
) -> Element {
    use crate::interp::legacy::machine_jit::Access;
    let size = u64::from(elem);
    let si = cpu.gpr[6] & 0xffff_ffff;
    let di = cpu.gpr[7] & 0xffff_ffff;
    let beyond = |offset: u64| offset + size - 1 > u64::from(u32::MAX);
    if (kind != STRING_STOS && beyond(si)) || (kind != STRING_LODS && beyond(di)) {
        return Element::Defer;
    }
    let value = if kind == STRING_STOS {
        cpu.gpr[0]
    } else {
        match string_access(ctx, cpu, memory, mask, routed, order, si, size, None, ip) {
            Access::Done(value) => {
                fill(ctx, cpu, memory, mask, routed, si, size);
                value
            }
            Access::Served(_) => return served_element(),
            Access::Defer => return Element::Defer,
        }
    };
    if kind == STRING_LODS {
        cpu.write_gpr(0, value, elem);
        return Element::Done;
    }
    match string_access(
        ctx,
        cpu,
        memory,
        mask,
        routed,
        order,
        di,
        size,
        Some(value),
        ip,
    ) {
        Access::Done(_) => {
            fill(ctx, cpu, memory, mask, routed, di, size);
            Element::Done
        }
        Access::Served(_) => served_element(),
        Access::Defer => Element::Defer,
    }
}

/// A string element's access never takes the in-block device path
/// (`devices` false), so no device serves it here: a device page defers
/// the element and the interpreter's re-execution issues the exit.
#[cold]
fn served_element() -> Element {
    debug_assert!(false, "a string element was served in process");
    Element::Defer
}

/// The elements of `cpu`'s string from its current one that lie in pages
/// the view holds for this CPL, at most `left`, done in place on the host:
/// 0 when the first element does not qualify. The source page needs a read
/// tag; the destination page a write tag (RAM with a code-tag word and,
/// paged, a write right and D set), no code tag set on it or no code in
/// the run's bytes, and no watched page in the memory, so a store needs no
/// notice (`Memory::note_write`). Each tag
/// is read again after the run, as inline stores do, and a notice a racing
/// tag or watch asks for is made for the run's bytes.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn run(
    ctx: &MemCtx,
    cpu: &mut CpuState,
    memory: &crate::Memory,
    routed: bool,
    order: u8,
    kind: u64,
    elem: u8,
    left: u64,
) -> u64 {
    if routed || left == 0 {
        return 0;
    }
    // SAFETY: the watch count `Memory` keeps for the whole run.
    let watch = unsafe { &*(ctx.watch_count_ptr as *const std::sync::atomic::AtomicUsize) };
    if kind != STRING_LODS && watch.load(Ordering::Relaxed) != 0 {
        return 0;
    }
    let size = u64::from(elem);
    let back = cpu.flags.df;
    let (read_tag, write_tag) = tag_offsets(cpu.legacy.cpl);
    // SAFETY: a compiling Machine run points `ret_stack` at its vCPU's view;
    // entries are copied out, no reference kept.
    let view = ctx.ret_stack as *const MachineTlb;
    let entry = |linear: u64| unsafe { (*view).entries[(linear >> 12) as usize % TLB_SLOTS] };
    let tag = |e: &FastEntry, offset: i32| match offset {
        ENTRY_READ_TAG => e.read_tag,
        ENTRY_WRITE_TAG => e.write_tag,
        ENTRY_USER_READ_TAG => e.user_read_tag,
        _ => e.user_write_tag,
    };
    // The elements from `offset` that lie in its page, in the string's
    // direction; 0 when the first crosses the page's end.
    let in_page = |offset: u64| {
        let within = offset & 0xfff;
        if within + size > 0x1000 {
            0
        } else if back {
            within / size + 1
        } else {
            (0x1000 - within) / size
        }
    };
    let mut n = left;
    let si = cpu.gpr[6] & 0xffff_ffff;
    let di = cpu.gpr[7] & 0xffff_ffff;
    let source = if kind != STRING_STOS {
        let e = entry(si);
        if u64::from(tag(&e, read_tag)) != (si >> 12) + 1 {
            return 0;
        }
        if memory.region_kind(u64::from(e.frame) << 12, 1) != Ok(crate::RegionKind::Ram) {
            return 0;
        }
        n = n.min(in_page(si));
        Some(e.addend.wrapping_add(si))
    } else {
        None
    };
    let target = if kind != STRING_LODS {
        let e = entry(di);
        // SAFETY: a write tag names a page whose code-tag word exists
        // (`MachineTlb::fill`), live for the run.
        let code = |e: &FastEntry| unsafe {
            (*(e.tag_word as *const AtomicU64)).load(Ordering::Relaxed) >> e.tag_bit & 1 != 0
        };
        if u64::from(tag(&e, write_tag)) != (di >> 12) + 1 {
            return 0;
        }
        n = n.min(in_page(di));
        Some((e, e.addend.wrapping_add(di), code(&e)))
    } else {
        None
    };
    if n == 0 {
        return 0;
    }
    let bytes = n * size;
    // The lowest byte of the run from its first element's address.
    let low = |first: u64| {
        if back {
            first.wrapping_sub(bytes - size)
        } else {
            first
        }
    };
    let written = |e: &FastEntry| (u64::from(e.frame) << 12) | (low(di) & 0xfff);
    if let Some((e, _, true)) = &target {
        // Beside the page's code, the run needs no notice either.
        if memory.code_covered(written(e), bytes) {
            return 0;
        }
    }
    // SDM Vol 3A §11.2.4 p. 11-14: the stores of a fast-string operation may be
    // performed out of order; the run is ordered against other accesses as
    // the helpers' accesses are (`interp::ordering`).
    let _ordering = Fences::new(order);
    // SAFETY: each address lies in a page the view holds as RAM (or ROM for
    // a source) of the backing, which the run retains; the run stays inside
    // both pages.
    unsafe {
        match (source, target) {
            (Some(from), Some((_, to, _))) => {
                movs(from, to, elem, n, back, memory.has_code_aliases())
            }
            (None, Some((_, to, _))) => stos(low(to), cpu.gpr[0], elem, n),
            (Some(from), None) => {
                let last = if back {
                    from.wrapping_sub(bytes - size)
                } else {
                    from.wrapping_add(bytes - size)
                };
                cpu.write_gpr(0, load(last, elem), elem);
            }
            (None, None) => unreachable!("a string with neither operand"),
        }
    }
    if let Some((e, _, _)) = target {
        // As an inline store's barrier (`machine_note`): a code tag or a watch
        // that another thread set during the run is reported for its bytes.
        // SAFETY: as above.
        let code = unsafe {
            (*(e.tag_word as *const AtomicU64)).load(Ordering::Relaxed) >> e.tag_bit & 1 != 0
        };
        if code || watch.load(Ordering::Relaxed) != 0 {
            memory.note_write(written(&e), bytes as usize);
        }
    }
    n
}

/// One host element of `elem` bytes at `host`.
///
/// # Safety
/// `host` is readable for `elem` bytes.
#[inline(always)]
unsafe fn load(host: u64, elem: u8) -> u64 {
    // SAFETY: the caller's.
    unsafe {
        match elem {
            1 => u64::from(std::ptr::read_volatile(host as *const u8)),
            2 => u64::from(std::ptr::read_unaligned(host as *const u16)),
            _ => u64::from(std::ptr::read_unaligned(host as *const u32)),
        }
    }
}

/// Store the low `elem` bytes of `value` at `host`.
///
/// # Safety
/// `host` is writable for `elem` bytes.
#[inline(always)]
unsafe fn put(host: u64, value: u64, elem: u8) {
    // SAFETY: the caller's.
    unsafe {
        match elem {
            1 => std::ptr::write_volatile(host as *mut u8, value as u8),
            2 => std::ptr::write_unaligned(host as *mut u16, value as u16),
            _ => std::ptr::write_unaligned(host as *mut u32, value as u32),
        }
    }
}

/// `n` MOVS elements from host `from` to host `to`, the first elements'
/// addresses, stepping down with `back`. Element by element, each read
/// before its store, the result is a block move unless a store lands on a
/// later element's source: ahead of the source in the string's direction,
/// within the run. That overlap repeats the elements as the iterations do;
/// any other is a `memmove` of the run. With a declared code alias
/// (`Memory::declare_code_alias`) two host addresses can share storage, so
/// the host addresses do not show the overlap: the run goes element by
/// element.
///
/// # Safety
/// Both runs lie in host memory the caller validated.
unsafe fn movs(from: u64, to: u64, elem: u8, n: u64, back: bool, aliased: bool) {
    let size = u64::from(elem);
    let bytes = n * size;
    let ahead = if back {
        from.wrapping_sub(to)
    } else {
        to.wrapping_sub(from)
    };
    if aliased || (ahead != 0 && ahead < bytes) {
        for i in 0..n {
            let offset = i * size;
            let (s, d) = if back {
                (from.wrapping_sub(offset), to.wrapping_sub(offset))
            } else {
                (from.wrapping_add(offset), to.wrapping_add(offset))
            };
            // SAFETY: inside the runs.
            unsafe { put(d, load(s, elem), elem) };
        }
        return;
    }
    let (s, d) = if back {
        (
            from.wrapping_sub(bytes - size),
            to.wrapping_sub(bytes - size),
        )
    } else {
        (from, to)
    };
    // SAFETY: inside the runs; `copy` allows them to overlap.
    unsafe { std::ptr::copy(s as *const u8, d as *mut u8, bytes as usize) };
}

/// `n` STOS elements of `value` from host `low` up.
///
/// # Safety
/// The run lies in host memory the caller validated.
unsafe fn stos(low: u64, value: u64, elem: u8, n: u64) {
    // SAFETY: inside the run.
    unsafe {
        if elem == 1 {
            std::ptr::write_bytes(low as *mut u8, value as u8, n as usize);
            return;
        }
        for i in 0..n {
            put(low + i * u64::from(elem), value, elem);
        }
    }
}

/// The ordering a helper's access gets in this tier (`interp::ordering`),
/// for a host run of loads and stores. The barriers are held for their drop.
#[allow(dead_code)]
enum Fences {
    None,
    AcqRel(crate::interp::ordering::Barrier<1>),
    Tso(crate::interp::ordering::Barrier<2>),
}

impl Fences {
    #[inline(always)]
    fn new(order: u8) -> Self {
        use crate::interp::ordering::{Barrier, Direction};
        match order {
            0 => Self::None,
            1 => Self::AcqRel(Barrier::new(Some(Direction::ReadWrite), true)),
            _ => Self::Tso(Barrier::new(Some(Direction::ReadWrite), true)),
        }
    }
}

/// The access configuration's routing bit: set, compiled accesses always
/// call the helpers (no inline path).
pub const CONFIG_ROUTED: u64 = 1 << 32;

/// A20 was enabled in the unit key. Direct reloads may preserve their
/// chain only when they cannot change `raw_direct` (decision-34 §7).
pub const CONFIG_A20_ENABLED: u64 = 1 << 35;

/// Whether a singleton is a compiled same-level far CALL or RETF.
pub fn far_block(ir: &crate::ir::IrBlock) -> bool {
    crate::interp::legacy::machine_jit::far_block(ir)
}

/// Same-level far-transfer helper; meta contains width, return bit (8),
/// RETF release (16..32), and CALL return IP (32..64).
///
/// # Safety
/// As [`machine_load`]; `ret_stack` names this vCPU's Machine view.
pub unsafe extern "C" fn machine_far(
    cpu: *mut u8,
    mem: *mut u8,
    meta: u64,
    ip: u64,
    selector: u64,
    config: u64,
    _time_enabled: u64,
) -> u64 {
    // SAFETY: the compiled ABI supplies live per-vCPU state and run context.
    let (cpu, ctx) = unsafe { (&mut *(cpu as *mut CpuState), &mut *(mem as *mut MemCtx)) };
    // SAFETY: the run retains its memory and view throughout the compiled call.
    let memory = unsafe { &*(ctx.mem_self as *const crate::Memory) };
    let (mask, routed, order) = split(config);
    let tlb = if cpu.legacy.cr0 & PAGING != 0 {
        if ctx.ret_stack == 0 {
            return ACCESS_DEFER;
        }
        // SAFETY: the run owns this view, synced with its paging source.
        let source = unsafe { (*(ctx.ret_stack as *const MachineTlb)).source };
        if source == 0 {
            return ACCESS_DEFER;
        }
        // SAFETY: the paging source outlives this call.
        Some(unsafe { &*(source as *const PagedTlb) })
    } else {
        None
    };
    if !crate::interp::legacy::machine_jit::far_transfer(
        cpu,
        memory,
        tlb,
        mask,
        routed,
        order,
        meta,
        ip,
        selector as u16,
    ) {
        return ACCESS_DEFER;
    }
    if ctx.ret_stack != 0 {
        // SAFETY: the view and return ring are private to the calling vCPU.
        unsafe {
            (*(ctx.ret_stack as *mut MachineTlb)).ring.sp = 0;
        }
    }
    ACCESS_DONE
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn operand_refusals_follow_mapping_gate_and_slot_changes() {
        use crate::{Prot, RegionKind, Vm, VmConfig};
        let mut vm = Vm::new(VmConfig::flat(0x210000));
        vm.map(0x5000, 0x1000, Prot::RW, RegionKind::Ram).unwrap();
        vm.map(0x105000, 0x1000, Prot::RW, RegionKind::Trap)
            .unwrap();
        vm.map(0x205000, 0x1000, Prot::RW, RegionKind::Ram).unwrap();
        vm.write_bytes(0x5000, &[17]).unwrap();
        vm.write_bytes(0x205000, &[23]).unwrap();
        let mut cpu = CpuState::default();
        cpu.legacy.a20_enabled = 1;
        let mut view = OperandView::default();
        view.begin_memory(&vm.mem);
        assert_eq!(view.read_bus::<false>(&vm.mem, 0x105000, 1), None);
        assert!(view.refused(0x105000));
        assert_eq!(
            view.read::<false, 0>(&cpu, &vm.mem, None, 0xffff, 0x105000, 1, true, false),
            Some(17)
        );
        assert_eq!(
            view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x105000, 1, true, false),
            None
        );
        for size in [1, 2, 4] {
            assert_eq!(view.read_bus::<false>(&vm.mem, 0x105000, size), None);
            assert_eq!(view.write_bus::<false>(&vm.mem, 0x105000, 7, size), None);
        }
        // A colliding page must replace the refusal, without granting the old page.
        assert_eq!(view.read_bus::<false>(&vm.mem, 0x205000, 1), Some(23));
        assert!(!view.refused(0x105000));
        assert_eq!(view.read_bus::<false>(&vm.mem, 0x105000, 1), None);
        // SDM Vol 3A §11.7.13.4: asserted A20M# clears physical bit 20.
        cpu.legacy.a20_enabled = 0;
        assert_eq!(
            view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x105000, 1, true, false),
            Some(17)
        );
        cpu.legacy.a20_enabled = 1;
        view.prepare_unpaged(&cpu, u32::MAX);
        assert_eq!(
            view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x105000, 1, true, false),
            None
        );
        for kind in [RegionKind::Ram, RegionKind::Trap, RegionKind::Ram] {
            vm.unmap(0x105000, 0x1000).unwrap();
            vm.map(0x105000, 0x1000, Prot::RW, kind).unwrap();
            view.begin_memory(&vm.mem);
            let ram = kind == RegionKind::Ram;
            assert_eq!(view.read_bus::<false>(&vm.mem, 0x105000, 1).is_some(), ram);
            assert_eq!(
                view.write_bus::<false>(&vm.mem, 0x105000, 29, 1).is_some(),
                ram
            );
            assert_eq!(view.refused(0x105000), !ram);
        }
    }

    #[test]
    fn operand_view_bus_misses_preserve_gated_entries() {
        let mut vm = crate::Vm::new(crate::VmConfig::flat(0x10000));
        vm.map(0, 0x10000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        for (a20, mask) in [
            (true, 0xffffff),
            (false, 0xffffff),
            (false, u32::MAX),
            (true, u32::MAX),
        ] {
            let mut view = OperandView::default();
            let mut cpu = CpuState::default();
            cpu.legacy.a20_enabled = u8::from(a20);
            assert_eq!(
                view.read::<false, 0>(&cpu, &vm.mem, None, mask, 0x5000, 2, true, false),
                Some(0)
            );
            assert_eq!(view.read_bus::<false>(&vm.mem, 0x6000, 2), Some(0));
            let pointer = view.inner.get_mut().active as *const MachineTlb;
            // SAFETY: this test is the sole accessor of the retained allocation.
            let table = unsafe { &*pointer };
            assert_eq!((table.a20, table.mask, table.paged), (a20, mask, false));
            assert_eq!(
                table.entries[5].read_tag, 6,
                "bus miss discarded a gated entry"
            );
        }
    }

    #[test]
    fn operand_view_attaches_without_losing_warm_entries() {
        let mut vm = crate::Vm::new(crate::VmConfig::flat(0x10000));
        vm.map(0, 0x10000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x5000, &[17]).unwrap();
        let mut view = OperandView::default();
        assert_eq!(view.read_bus::<false>(&vm.mem, 0x5000, 1), Some(17));
        let compiled = Box::new(std::cell::UnsafeCell::new(MachineTlb::default()));
        view.attach(&compiled);
        assert!(view.inner.get_mut().owned.is_none());
        assert_eq!(view.inner.get_mut().active, compiled.get() as usize);
        // SAFETY: this test is the sole owner of the attached cell.
        assert_eq!(unsafe { &*compiled.get() }.entries[5].bus_read_tag, 6);
        assert!(view.write_bus::<false>(&vm.mem, 0x5000, 23, 1).is_some());
        assert_eq!(view.read_bus::<false>(&vm.mem, 0x5000, 1), Some(23));
        view.begin_memory(&vm.mem);
        // The first following run names its mapping and clears that same cell.
        // SAFETY: the test still owns it exclusively.
        assert_eq!(unsafe { &*compiled.get() }.entries[5].bus_read_tag, 0);
        assert_eq!(view.read_bus::<false>(&vm.mem, 0x5000, 1), Some(23));
    }

    #[test]
    fn operand_scope_drops_and_clones_clear_the_handle() {
        let mut cpu = CpuState::default();
        let view = OperandView::default();
        {
            // SAFETY: both locals outlive the scope and stay at these addresses.
            let _scope = unsafe { OperandScope::enter(std::ptr::addr_of_mut!(cpu), &view) };
            assert!(cpu.machine_operand_view.token().with(|_| ()).is_some());
            assert!(cpu
                .clone()
                .machine_operand_view
                .token()
                .with(|_| ())
                .is_none());
        }
        assert!(cpu.machine_operand_view.token().with(|_| ()).is_none());
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: as above; unwinding drops the scope before either local.
            let _scope = unsafe { OperandScope::enter(std::ptr::addr_of_mut!(cpu), &view) };
            panic!("scope unwind witness");
        }));
        assert!(result.is_err());
        assert!(cpu.machine_operand_view.token().with(|_| ()).is_none());
    }

    /// Generated code reads `FastEntry` fields at these offsets and indexes the
    /// view with `ENTRY_SHIFT` (decision-30 §4).
    #[test]
    fn fast_entry_layout_matches_generated_code() {
        assert_eq!(size_of::<FastEntry>(), 1 << ENTRY_SHIFT);
        assert_eq!(align_of::<FastEntry>(), 64);
        assert_eq!(offset_of!(FastEntry, read_tag) as i32, ENTRY_READ_TAG);
        assert_eq!(offset_of!(FastEntry, write_tag) as i32, ENTRY_WRITE_TAG);
        assert_eq!(offset_of!(FastEntry, addend) as i32, ENTRY_ADDEND);
        assert_eq!(offset_of!(FastEntry, bus_read_tag), 40);
        assert_eq!(offset_of!(FastEntry, bus_write_tag), 44);
        assert_eq!(offset_of!(FastEntry, checked_tag), 48);
        assert_eq!(offset_of!(FastEntry, tag_word) as i32, ENTRY_TAG_WORD);
        assert_eq!(offset_of!(FastEntry, frame) as i32, ENTRY_FRAME);
        assert_eq!(offset_of!(FastEntry, tag_bit) as i32, ENTRY_TAG_BIT);
        assert_eq!(
            offset_of!(FastEntry, user_read_tag) as i32,
            ENTRY_USER_READ_TAG
        );
        assert_eq!(
            offset_of!(FastEntry, user_write_tag) as i32,
            ENTRY_USER_WRITE_TAG
        );
        assert_eq!(tag_offsets(0), (ENTRY_READ_TAG, ENTRY_WRITE_TAG));
        assert_eq!(tag_offsets(3), (ENTRY_USER_READ_TAG, ENTRY_USER_WRITE_TAG));
        assert_eq!(offset_of!(MachineTlb, entries), 0);
        assert_eq!(offset_of!(MachineTlb, ring) as i64, RING_OFFSET);
        assert_eq!(RING_OFFSET % 8, 0);
        assert!(TLB_SLOTS.is_power_of_two());
        assert_eq!(
            size_of::<[FastEntry; TLB_SLOTS]>(),
            TLB_SLOTS << ENTRY_SHIFT
        );
    }
}
