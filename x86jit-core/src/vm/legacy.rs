//! Context caches and the shared Application/Machine dispatcher (decision-23 §5;
//! decision-20; spec.md §§9, 17). Machine and the Real16 alias stay interpreted.
use super::*;
use crate::interp::legacy::BlockWalk;
use crate::legacy::{
    derive_legacy_context, CpuGeneration, LegacyCpuState, MachineContext, MachineRegime, SegmentId,
};
use crate::IrOp;
use iced_x86::{Decoder, DecoderError};
use std::hash::{Hash, Hasher};

// The NMI input's cold helpers (spec.md §17.10), in their own module so that
// this module's hot dispatcher code keeps its code-generation unit.
mod nmi;
mod paging;
pub(crate) use paging::DEFAULT_PROOF_BUDGET as DEFAULT_PAGED_PROOF_BUDGET;
pub(super) use paging::PROOF_PAGES_ASSUMES;

mod compiled;
pub(crate) use compiled::compiled_string_state;
pub(super) use compiled::ADMISSION_MEMO_ASSUMES;
pub(super) use compiled::MEMO_ENTRY_ASSUMES;
pub(super) use links::SUCCESSOR_LINKS_ASSUMES;
pub(super) use paging::LANE_SLOTS_ASSUMES;
pub(super) use proof_map::PROOF_BYTES_ASSUMES;

#[cfg(feature = "test-hooks")]
pub(crate) mod diag;
mod flat32;
pub(super) mod links;
pub(super) mod live;
mod port_strings;
#[cfg(feature = "test-hooks")]
mod proof_census;
mod proof_map;
#[cfg(feature = "test-hooks")]
mod reference;
mod shape;
use shape::{CodePlace, CodeShape};

/// Whether this thread runs a reference run (`Vm::set_reference_mode_for_test`):
/// the proof maps and the paged selection serial are not trusted.
#[inline(always)]
pub(super) fn reference_on() -> bool {
    #[cfg(feature = "test-hooks")]
    return reference::on();
    #[cfg(not(feature = "test-hooks"))]
    false
}

/// VM-issued paging proof identity (decision-27). A process-wide issuer keeps
/// domains distinct even when a vCPU moves between VMs; zero is never issued.
pub(crate) fn paging_generation() -> crate::vm::invalidation::TlbGeneration {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    crate::vm::invalidation::TlbGeneration::new(
        NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("paging proof identifiers exhausted"),
    )
}

pub use compiled::{ChainEdgeAction, MachineJitCounters, MachineJitMode};
#[cfg(feature = "test-hooks")]
pub use compiled::{
    ChainEndCensus, ChainEndStats, ColdCensus, ColdKey, ColdKeyStats, LastTransfer, SegmentCensus,
    SegmentRow, SegmentStart, SmcCensus,
};
use nmi::External;
pub(super) use nmi::{NMI_BLOCKED, NMI_REMEMBERED};
#[cfg(feature = "test-hooks")]
pub use proof_census::{ProofMapCensus, ProofMapStats};

/// Machine dispatch counters for cost probes, compiled only with
/// `test-hooks`: blocks executed, context reselections, lifts, proof hits
/// and successor links followed.
#[cfg(feature = "test-hooks")]
pub(crate) mod probes {
    use std::cell::Cell;
    pub(crate) const BLOCKS: usize = 0;
    pub(crate) const RESELECTIONS: usize = 1;
    pub(crate) const LIFTS: usize = 2;
    pub(crate) const PROOFS: usize = 3;
    pub(crate) const LINKS: usize = 4;
    thread_local! {
        pub(crate) static COUNTS: [Cell<u64>; 5] = const {
            [Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0)]
        };
    }
    pub(crate) fn bump(index: usize) {
        COUNTS.with(|c| c[index].set(c[index].get() + 1));
    }
}
macro_rules! probe {
    ($index:ident) => {
        #[cfg(feature = "test-hooks")]
        crate::vm::legacy::probes::bump(crate::vm::legacy::probes::$index);
    };
}
use probe;

/// A proof-map drop cause (`proof_map::Why`): the named
/// `diag::ReliftCause` with `test-hooks`, `()` otherwise.
#[cfg(feature = "test-hooks")]
macro_rules! why {
    ($($cause:tt)*) => {
        crate::vm::legacy::diag::ReliftCause::$($cause)*
    };
}
#[cfg(not(feature = "test-hooks"))]
macro_rules! why {
    ($($cause:tt)*) => {
        ()
    };
}
use why;

impl Vcpu {
    /// Same-class, same-identity paged selections retained since the last call.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn take_skipped_paged_selections_for_test(&mut self) -> u64 {
        self.legacy_execution
            .as_mut()
            .map_or(0, |e| std::mem::take(&mut e.recent.skipped_selections))
    }

    /// Thread-local Machine dispatch counters since the last call: blocks
    /// executed, context reselections, lifts, proof hits, the op walks of
    /// the protected and paged instruction walks and successor links
    /// followed. Cost probes only.
    /// The unpaged Flat32/Segmented proofs' weight in bytes now
    /// (`flat32::weight`) and its peak since the last call. Diagnostics only.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn take_proof_bytes_for_test(&mut self) -> (usize, usize) {
        self.legacy_execution
            .as_mut()
            .map_or((0, 0), |e| e.flat32.take_weight())
    }

    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn take_machine_counters_for_test() -> [u64; 6] {
        let [blocks, reselections, lifts, proofs, links] =
            probes::COUNTS.with(|c| c.each_ref().map(|c| c.replace(0)));
        let walks = crate::interp::legacy::WALKS.with(|walks| walks.replace(0));
        [blocks, reselections, lifts, proofs, walks, links]
    }
}

// The block and context maps below (`Execution`, `flat32::State`,
// `paging::State`) are per vCPU and keyed only by values the engine derives:
// guest addresses and CPU-state stamps, engine-issued owner, context and
// generation identities, and the selected model's semantics identity. The
// embedder supplies only the guest state and the model, and whoever chooses
// either already runs whatever it wants on this CPU: a colliding key set can
// only slow this vCPU's own dispatch. HashDoS resistance buys nothing here,
// so the maps use the multiply-rotate `BlockHasher` instead of SipHash. A
// `LegacyContextStamp` is large but is hashed only when a context change misses
// the `recent` lists; a steady context compares stamps and never hashes them,
// so the stamp carries no cached hash.
type EngineMap<K, V> =
    HashMap<K, V, std::hash::BuildHasherDefault<crate::cache::cache_hash::BlockHasher>>;

#[cfg(feature = "test-hooks")]
impl diag::DiagKey for LegacyBlockKey {
    fn site(&self) -> u64 {
        u64::from(self.linear_fetch)
    }
    fn fields(&self) -> Vec<(&'static str, u64)> {
        vec![
            ("owner", self.owner_id),
            ("context", self.context_id),
            ("model", self.model_semantics_id),
            ("decode_bits", u64::from(self.decode_bits)),
            ("stack_bits", u64::from(self.stack_bits)),
            ("regime", self.regime as u64),
            ("ip", u64::from(self.decode_ip)),
            ("linear", u64::from(self.linear_fetch)),
            ("mxcsr_mode", u64::from(self.mxcsr_mode)),
        ]
    }
}

// The retained context stamp guards the segment class. Flat32 and paging
// also own separate proof maps, so the shared key need not hash that class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LegacyBlockKey {
    owner_id: u64,
    context_id: u64,
    model_semantics_id: u64,
    decode_bits: u8,
    stack_bits: u8,
    regime: MachineRegime,
    decode_ip: u32,
    linear_fetch: u32,
    mxcsr_mode: u32,
}
impl Hash for LegacyBlockKey {
    // Every field, packed losslessly into five words: one hasher round each.
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.owner_id);
        state.write_u64(self.context_id);
        state.write_u64(self.model_semantics_id);
        state.write_u64(
            u64::from(self.decode_bits)
                | (u64::from(self.stack_bits) << 8)
                | (u64::from(self.regime as u8) << 16)
                | (u64::from(self.mxcsr_mode) << 32),
        );
        state.write_u64(u64::from(self.decode_ip) | (u64::from(self.linear_fetch) << 32));
    }
}
// `eq` below is the derived field-by-field comparison, so the derived `Hash` agrees.
#[allow(clippy::derived_hash_with_manual_eq)]
#[derive(Clone, Copy, Eq, Hash)]
struct LegacyContextStamp {
    model: LegacyCpuModel,
    state: LegacyCpuState,
    selectors: [u16; 6],
    system_flags: u64,
}
// The derived comparison, field by field, inlined into the per-run context check
// (a codegen pin: the derived `#[inline]` leaves the choice to the inliner).
impl PartialEq for LegacyContextStamp {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.model == other.model
            && self.state == other.state
            && self.selectors == other.selectors
            && self.system_flags == other.system_flags
    }
}
#[cfg(feature = "test-hooks")]
impl LegacyContextStamp {
    /// Every guarded field, named, for the relift diagnostics (xj-to9.53).
    fn diag_fields(&self) -> Vec<(&'static str, String)> {
        const SELECTORS: [&str; 6] = ["cs", "ds", "es", "ss", "fs", "gs"];
        const CACHES: [&str; 6] = [
            "cs.cache", "ds.cache", "es.cache", "ss.cache", "fs.cache", "gs.cache",
        ];
        let s = &self.state;
        let cache = |c: &crate::legacy::SegmentCache| {
            format!(
                "{:x}/{:x}/{:x}{}{}",
                c.base,
                c.limit,
                c.attributes,
                if c.unusable != 0 { "/unusable" } else { "" },
                if c.reserved != 0 { "/reserved" } else { "" }
            )
        };
        let system =
            |t: &crate::legacy::SystemSegment| format!("{:x}:{}", t.selector, cache(&t.cache));
        let mut fields = vec![
            ("model", format!("{:x}", self.model.model_semantics_id)),
            ("cr0", format!("{:x}", s.cr0)),
            ("cr3", format!("{:x}", s.cr3)),
            ("gdtr", format!("{:x}/{:x}", s.gdtr.base, s.gdtr.limit)),
            ("idtr", format!("{:x}/{:x}", s.idtr.base, s.idtr.limit)),
            ("ldtr", system(&s.ldtr)),
            ("tr", system(&s.tr)),
            ("cpl", s.cpl.to_string()),
            ("a20", s.a20_enabled.to_string()),
            ("reset_fetch", s.reset_fetch.to_string()),
            ("reserved", s.reserved.to_string()),
            ("eflags", format!("{:x}", self.system_flags)),
        ];
        for i in 0..6 {
            fields.push((SELECTORS[i], format!("{:x}", self.selectors[i])));
            fields.push((CACHES[i], cache(&s.segments[i])));
        }
        fields
    }
}

impl LegacyContextStamp {
    /// The stamp a context identity of `class` names (xj-to9.53). Flat32
    /// IR reads FS and GS only through checked `Address` ops of their live
    /// caches (`lift::legacy::flat32_addresses`), and their caches take no
    /// part in Flat32 admission (`legacy::derive_context` reads CS, DS, ES
    /// and SS), so Flat32 identities leave both segments out: code that
    /// reloads FS or GS keeps one identity and its proofs. Segmented proofs
    /// bake FS and GS caches (`flat32::specialize_segments`).
    ///
    /// Flat32 and Segmented identities go further (xj-to9.56): they
    /// name only what their lift reads. A lift reads the guest bytes at the
    /// key's linear fetch address through the CS cache and the A20 line
    /// (`fetch_watched`, `legacy::physical_span`), the `MachineContext`
    /// (derived from the model, CR0.PE and PG, the CPL, the reset fetch and
    /// NEC state, EFLAGS.VM and the segment caches), CR0.AM
    /// (`lift::legacy::alignment_mask`) and, for Segmented, every segment
    /// cache (`flat32::specialize_segments`). Selectors, GDTR, IDTR, LDTR,
    /// TR, CR3 (no paging), the other CR0 bits and EFLAGS IOPL and NT are
    /// read live by the helpers that use them, and a Flat32 class proves CS,
    /// DS, ES and SS flat, so only their D/B bits (also in the key) remain.
    /// An extended-memory runtime's reflection that changes only the IDTR,
    /// or loads another selector with an identical flat descriptor, keeps
    /// its identity and its proofs. The class itself is part of the
    /// identity, in the output-only CR2 slot.
    ///
    /// Paged dispatcher selections use `live_identity` for Segmented and
    /// Checked, and `reduced_identity` for Flat32 (decision-20 amendment,
    /// 2026-12-01). The class is rederived after context changes, since data
    /// caches omitted by the identity still decide class admission.
    /// Unpaged Checked identities name CS and SS.B; their data accesses are live.
    /// Direct states keep complete stamps, including their Checked SMC blocks.
    #[inline(always)]
    fn reduced(cpu: &CpuState, class: crate::SegmentClass) -> bool {
        match class {
            crate::SegmentClass::Flat32 => true,
            crate::SegmentClass::Segmented => cpu.legacy.cr0 & (1 << 31) == 0,
            crate::SegmentClass::Checked => cpu.legacy.cr0 & (1 << 31) == 0 && !direct_shaped(cpu),
            _ => false,
        }
    }

    /// Whether the paged proofs' identity of `class` at this paged state is
    /// the live-segment identity (`live_identity`, xj-to9.104): a paged
    /// Segmented or Checked state, V86 among them. The dispatcher uses the
    /// same identity after deriving the class from the live state.
    ///
    /// A paged Segmented or Checked lift reads what an unpaged Checked one
    /// reads (`reduced`): the code bytes through the CS cache, the CPL (the
    /// U/S check of each fetch) and A20, the `MachineContext` (the model,
    /// CR0.PE and PG, EFLAGS.VM, the CPL, the class, CS.D and SS.B), CR0.AM
    /// and the model profile; the page walk of each fetch is covered by the
    /// proof key's frame and CR0 and by the revalidation of its code pages
    /// (`paging::Key`, `paging::pages_hold`), as for paged Flat32. A
    /// Segmented lift also bakes the caches its identity names, CS and SS
    /// (`flat32::specialize_segments`): every DS, ES, FS and GS operand is a
    /// live `Address` check of the live cache (`legacy::access`), as is
    /// every operand of a Checked lift (`legacy::virtual8086_access` in
    /// V86). Selectors, descriptor tables, TR, IOPL, NT and CR3 are read
    /// live by the helpers that use them, as in the unpaged reductions. A
    /// 16-bit application whose module calls reload DS and ES, and a V86
    /// program that reloads its paragraphs, keep one identity per code and
    /// stack segment, and its proofs.
    #[inline(always)]
    fn live_segments(cpu: &CpuState, class: crate::SegmentClass) -> bool {
        cpu.legacy.cr0 & (1 << 31) != 0
            && matches!(
                class,
                crate::SegmentClass::Segmented | crate::SegmentClass::Checked
            )
    }

    /// The live-segment identity of `class` (`live_segments`): the unpaged
    /// Checked identity's fields (`reduced_identity`) under `class`'s tag,
    /// with the whole SS cache for Segmented, whose lift bakes it.
    fn live_identity(cpu: &CpuState, model: LegacyCpuModel, class: crate::SegmentClass) -> Self {
        let mut stamp = Self::reduced_identity(cpu, model, crate::SegmentClass::Checked);
        stamp.state.cr2 = 1 + class as u32;
        if class == crate::SegmentClass::Segmented {
            stamp.state.segments[3] = cpu.legacy.segments[3];
        }
        stamp
    }

    /// Whether this stamp is the `live_identity` of `class` at the live
    /// state, read without building it.
    #[inline(always)]
    fn is_live_identity(
        &self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        class: crate::SegmentClass,
    ) -> bool {
        self.is_reduced_projection(cpu, model, class, true)
    }

    /// The identity of a `reduced` class.
    fn reduced_identity(cpu: &CpuState, model: LegacyCpuModel, class: crate::SegmentClass) -> Self {
        let l = &cpu.legacy;
        let mut state = crate::legacy::LegacyCpuState {
            cr0: l.cr0 & REDUCED_IDENTITY_CR0,
            cr2: 1 + class as u32,
            cpl: l.cpl,
            a20_enabled: l.a20_enabled,
            reset_fetch: l.reset_fetch,
            reserved: l.reserved,
            ..Default::default()
        };
        let mut system_flags = 0;
        match class {
            crate::SegmentClass::Segmented => state.segments = l.segments,
            crate::SegmentClass::Checked => {
                state.segments[0] = l.segments[0];
                state.segments[3].attributes = l.segments[3].attributes & 0x4000;
                system_flags = cpu.rflags_system & CHECKED_IDENTITY_FLAGS;
            }
            _ => {
                for (cache, live) in state.segments[..4].iter_mut().zip(&l.segments) {
                    cache.attributes = live.attributes & 0x4000;
                }
            }
        }
        Self {
            model,
            state,
            selectors: [0; 6],
            system_flags,
        }
    }

    /// A Flat32 `reduced_identity` as one word (xj-to9.75), the paged
    /// identity id of a Flat32 state (`paging::State`): bit 63 set, which no
    /// interned id (a counter from zero) reaches, then the CPL, A20, the
    /// reset-fetch and NEC state, the four D/B bits, CR0.PE, AM and PG, the
    /// class tag and the generation. Equal identities give equal words and
    /// distinct ones distinct words, but for the model's semantics id, which
    /// every paged proof key names and whose change drops every paged proof
    /// and link (`paging::State::reconcile`).
    fn reduced_word(&self) -> u64 {
        let s = &self.state;
        debug_assert_eq!(s.cr2, 1 + crate::SegmentClass::Flat32 as u32);
        let db = s.segments[..4].iter().enumerate().fold(0, |word, (i, c)| {
            word | (u64::from(c.attributes >> 14 & 1) << i)
        });
        let cr0 = u64::from(s.cr0 & 1) | u64::from(s.cr0 >> 17 & 2) | u64::from(s.cr0 >> 29 & 4);
        1 << 63
            | u64::from(s.cpl)
            | (u64::from(s.a20_enabled) << 8)
            | (u64::from(s.reset_fetch) << 16)
            | (u64::from(s.reserved) << 24)
            | (db << 32)
            | (cr0 << 36)
            | (u64::from(s.cr2) << 40)
            | ((self.model.generation as u64) << 48)
    }

    /// Whether this stamp is the `reduced_identity` of the live state, read
    /// without building it: the steady context check after every
    /// context-changing helper.
    #[inline(always)]
    fn is_reduced_identity(
        &self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        class: crate::SegmentClass,
    ) -> bool {
        self.is_reduced_projection(cpu, model, class, false)
    }

    /// `is_reduced_identity`, or with `live` `is_live_identity`: the
    /// Checked identity's fields under `class`'s tag, with the whole SS
    /// cache for Segmented (`live_identity`). The projection test
    /// (`identity_comparisons_name_exactly_their_projection`) pins each.
    #[inline(always)]
    fn is_reduced_projection(
        &self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        class: crate::SegmentClass,
        live: bool,
    ) -> bool {
        // The class tag (CR2) marks a reduced identity, whose other fields
        // `reduced_identity` leaves zero.
        let (s, l) = (&self.state, &cpu.legacy);
        let checked = |whole_ss: bool| {
            s.segments[0] == l.segments[0]
                && if whole_ss {
                    s.segments[3] == l.segments[3]
                } else {
                    s.segments[3].attributes == l.segments[3].attributes & 0x4000
                }
                && self.system_flags == cpu.rflags_system & CHECKED_IDENTITY_FLAGS
        };
        self.model == model
            && s.cr2 == 1 + class as u32
            && s.cr0 == l.cr0 & REDUCED_IDENTITY_CR0
            && s.cpl == l.cpl
            && s.a20_enabled == l.a20_enabled
            && s.reset_fetch == l.reset_fetch
            && s.reserved == l.reserved
            && match class {
                _ if live => checked(class == crate::SegmentClass::Segmented),
                crate::SegmentClass::Segmented => s.segments == l.segments,
                crate::SegmentClass::Checked => checked(false),
                _ => s.segments[..4]
                    .iter()
                    .zip(&l.segments)
                    .all(|(c, live)| c.attributes == live.attributes & 0x4000),
            }
    }

    fn new(cpu: &CpuState, model: LegacyCpuModel) -> Self {
        let mut state = cpu.legacy;
        state.cr2 = 0; // Output register, not a translation assumption.
        Self {
            model,
            state,
            selectors: [cpu.cs, cpu.ds, cpu.es, cpu.ss, cpu.fs, cpu.gs],
            system_flags: cpu.rflags_system & 0x27000,
        }
    }
    #[inline(always)]
    fn matches(&self, cpu: &CpuState, model: LegacyCpuModel) -> bool {
        self.compare(cpu, model, u32::MAX)
    }

    /// The paged proofs' identity (`paging::State`, xj-to9.70): the whole
    /// stamp with CR0's MP, EM and TS clear. Those bits gate ESC and WAIT
    /// (SDM Vol 3A §2.5; 80386 PRM §§11.1.2-11.1.4), which the interpreter
    /// tests when it executes the instruction (`LegacyOp::Coprocessor`);
    /// no lift reads them and no translation depends on them, so an
    /// operating system that hands the FPU over keeps its paged proofs.
    fn new_paged(cpu: &CpuState, model: LegacyCpuModel) -> Self {
        let mut stamp = Self::new(cpu, model);
        stamp.state.cr0 &= PAGED_IDENTITY_CR0;
        stamp
    }

    /// Whether this stamp is the paged identity (`new_paged`) of `cpu`. A
    /// reduced identity carries its class tag in CR2, which this one holds
    /// zero and `compare` does not compare.
    #[inline(always)]
    fn matches_paged(&self, cpu: &CpuState, model: LegacyCpuModel) -> bool {
        self.state.cr2 == 0 && self.compare(cpu, model, PAGED_IDENTITY_CR0)
    }

    /// Whether this stamp is the paged proofs' identity of `cpu` as `class`
    /// (xj-to9.75): the `live_identity` of a paged Segmented or Checked
    /// state (xj-to9.104), the `reduced_identity` of a reduced class, else
    /// the `new_paged` stamp.
    /// `live` is whether the paging state takes the live-segment identity
    /// here (`paging::State::live`).
    #[inline(always)]
    fn is_paged_identity(
        &self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        class: crate::SegmentClass,
        live: bool,
    ) -> bool {
        if live {
            self.is_live_identity(cpu, model, class)
        } else if Self::reduced(cpu, class) {
            self.is_reduced_identity(cpu, model, class)
        } else {
            self.matches_paged(cpu, model)
        }
    }

    // `matches`, comparing only the CR0 bits in `cr0`.
    #[inline(always)]
    fn compare(&self, cpu: &CpuState, model: LegacyCpuModel, cr0: u32) -> bool {
        #[inline(always)]
        fn cache_bits(c: &crate::legacy::SegmentCache) -> (u64, u64) {
            (
                u64::from(c.base) | (u64::from(c.limit) << 32),
                u64::from(c.attributes)
                    | (u64::from(c.unusable) << 16)
                    | (u64::from(c.reserved) << 24),
            )
        }
        #[inline(always)]
        fn table_bits(t: &crate::legacy::TableRegister) -> u64 {
            u64::from(t.base) | (u64::from(t.limit) << 32) | (u64::from(t.reserved) << 48)
        }
        #[inline(always)]
        fn system_bits(s: &crate::legacy::SystemSegment) -> (u64, u64) {
            (
                u64::from(s.selector)
                    | (u64::from(s.reserved) << 16)
                    | (u64::from(s.cache.base) << 32),
                u64::from(s.cache.limit)
                    | (u64::from(s.cache.attributes) << 32)
                    | (u64::from(s.cache.unusable) << 48)
                    | (u64::from(s.cache.reserved) << 56),
            )
        }
        #[inline(always)]
        fn tail_bits(s: &LegacyCpuState) -> u32 {
            u32::from(s.cpl)
                | (u32::from(s.a20_enabled) << 8)
                | (u32::from(s.reset_fetch) << 16)
                | (u32::from(s.reserved) << 24)
        }
        // Compare initialized fields, without reading padding or copying the
        // normalized state. CR2 remains output-only (decision-23 §5).
        let a = &self.state;
        let b = &cpu.legacy;
        let mut diff = u64::from(self.model != model)
            | u64::from(self.selectors != [cpu.cs, cpu.ds, cpu.es, cpu.ss, cpu.fs, cpu.gs])
            | (self.system_flags ^ (cpu.rflags_system & 0x27000))
            | u64::from((a.cr0 ^ b.cr0) & cr0)
            | u64::from(a.cr3 ^ b.cr3)
            | (table_bits(&a.gdtr) ^ table_bits(&b.gdtr))
            | (table_bits(&a.idtr) ^ table_bits(&b.idtr))
            | u64::from(tail_bits(a) ^ tail_bits(b));
        for (a, b) in a.segments.iter().zip(&b.segments) {
            let (a0, a1) = cache_bits(a);
            let (b0, b1) = cache_bits(b);
            diff |= (a0 ^ b0) | (a1 ^ b1);
        }
        for (a, b) in [(&a.ldtr, &b.ldtr), (&a.tr, &b.tr)] {
            let (a0, a1) = system_bits(a);
            let (b0, b1) = system_bits(b);
            diff |= (a0 ^ b0) | (a1 ^ b1);
        }
        diff == 0
    }

    /// A prefilter of the complete identity of `cpu` (`new`): its
    /// selectors, CPL, CR0, CR3 and stamped EFLAGS bits folded into one word
    /// (xj-to9.59). Equal identities have equal words; an equal word only
    /// names a candidate, which `is_identity_of` confirms field by field.
    #[inline(always)]
    fn quick(cpu: &CpuState) -> u64 {
        Self::quick_masked(cpu, u32::MAX)
    }

    /// `quick` of the paged identity (`new_paged`).
    #[inline(always)]
    fn quick_paged(cpu: &CpuState) -> u64 {
        Self::quick_masked(cpu, PAGED_IDENTITY_CR0)
    }

    #[inline(always)]
    fn quick_masked(cpu: &CpuState, cr0: u32) -> u64 {
        let l = &cpu.legacy;
        let fs_gs = u64::from(cpu.fs) | (u64::from(cpu.gs) << 16);
        let selectors = u64::from(cpu.cs)
            | (u64::from(cpu.ds) << 16)
            | (u64::from(cpu.es) << 32)
            | (u64::from(cpu.ss) << 48);
        let tail = fs_gs | (u64::from(l.cpl) << 32) | ((cpu.rflags_system & 0x27000) << 28);
        let control = u64::from(l.cr0 & cr0) | (u64::from(l.cr3) << 32);
        selectors ^ tail.rotate_left(8) ^ control.rotate_left(24)
    }

    /// Whether this stamp `==` the complete identity of `cpu` (`new`), read
    /// without building that stamp. A reduced identity (`reduced_identity`)
    /// carries its class tag in CR2, which a complete one holds zero and
    /// `matches` does not compare.
    #[inline(always)]
    fn is_identity_of(&self, cpu: &CpuState, model: LegacyCpuModel) -> bool {
        self.state.cr2 == 0 && self.compare(cpu, model, u32::MAX)
    }
}

/// Whether CS, DS, ES and SS prove Flat32 at the live CPL
/// (`legacy::flat32_cache`, as `derive_context` admits the class).
fn flat32_segments(cpu: &CpuState) -> bool {
    cpu.legacy.segments[..4]
        .iter()
        .enumerate()
        .all(|(i, c)| crate::legacy::flat32_cache(c, i, cpu.legacy.cpl))
}

/// CR0 as the paged identity names it: every bit but MP, EM and TS
/// (`LegacyContextStamp::new_paged`).
const PAGED_IDENTITY_CR0: u32 = !0xe;
/// Whether `cpu` is a Direct state (`legacy::derive_context`): CR0.PE clear,
/// no reset fetch, and every cache the one a real-mode load of its selector
/// makes. No Checked state is one.
#[cold]
#[inline(never)]
fn direct_shaped(cpu: &CpuState) -> bool {
    let l = &cpu.legacy;
    l.cr0 & 1 == 0
        && l.reset_fetch == 0
        && l.segments
            .iter()
            .zip([cpu.cs, cpu.ds, cpu.es, cpu.ss, cpu.fs, cpu.gs])
            .enumerate()
            .all(|(i, (cache, selector))| {
                *cache
                    == crate::legacy::SegmentCache {
                        base: u32::from(selector) << 4,
                        limit: 0xffff,
                        attributes: if i == SegmentId::Cs as usize {
                            0x9b
                        } else {
                            0x93
                        },
                        ..Default::default()
                    }
            })
}

/// EFLAGS as an unpaged Checked identity names it: VM (bit 17), which
/// selects the V86 regime (SDM Vol 3B §§23.2.1, 23.2.4 pp. 23-6–8; 80386 PRM
/// §§15.1–15.2 pp. 15-1–4).
const CHECKED_IDENTITY_FLAGS: u64 = 1 << 17;
/// CR0 as a reduced identity names it (`LegacyContextStamp::reduced_identity`):
/// PE (bit 0), AM (bit 18, `lift::legacy::alignment_mask`) and PG (bit 31,
/// `MachineContext::paging_enabled`), the bits a lift reads (SDM Vol 3A §2.5).
const REDUCED_IDENTITY_CR0: u32 = 1 | (1 << 18) | (1 << 31);
// Decision-20: the firmware-style transition loop uses four contexts. An
// extended-memory runtime's interrupt reflection walks through more than
// sixteen stamps (code, data and stack selectors, CR0.PE, IDTR) on every
// reflection (xj-to9.53), and a PC-class embedder's still created and
// evicted about 95 contexts a second at 64 (xj-to9.56): a cycle through
// more stamps than are retained evicts every one of them by LRU, the
// interrupted program's Flat32 identity included, which then relifts its
// whole working set under a new identity. 256 keeps such a cycle's
// identities, and so their proofs' keys, stable while still bounding
// churn; a retained stamp is about 200 bytes.
const MAX_RETAINED_CONTEXTS: usize = 256;
const RECENT_CONTEXTS: usize = 4;
// Checked one-instruction blocks retained per vCPU (xj-to9.56). The context
// LRU drops an evicted context's blocks, but each of 256 retained contexts
// keeps a block per instruction it ran, which only the program's size
// bounds. A block is one instruction's IR (about 1–2 KiB) and its bytes:
// about 4–8 MiB.
// Optimization row: checked blocks.
const MAX_CHECKED_BLOCKS: usize = 4096;
// Retired instructions after its latest code drop for which a Direct page
// keeps its one-instruction lowering (`smc_pages`, xj-to9.106). Without the
// bound only 16 newer retained pages release one, so a loader page that a
// rewrite retained once can step its code one instruction a turn for the
// rest of a run. A page still rewritten is retained again at its next drop,
// at the cost of one multi-instruction lift that the drop discards.
const SMC_PAGE_WINDOW: u64 = 1 << 16;

// Optimization row: retained contexts.
struct RetainedContext {
    id: u64,
    last_used: u64,
}

/// The recent identities and the selection state, boxed off the
/// dispatcher's hot fields (`Execution::recent`).
#[derive(Default)]
struct Recent {
    slots: [Option<RecentContext>; RECENT_CONTEXTS],
    paged_current: Option<usize>,
    paged_bits: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    complete_paged_selection: bool,
    #[cfg(feature = "test-hooks")]
    skipped_selections: u64,
    // `LegacyContextStamp::quick` of `stamp` when it is a complete identity.
    quick: u64,
    // The selection serial (xj-to9.59): advances at every `sync_class`, at
    // every Machine run entry and at every other write of a stamped field
    // outside a block walk (`context_dirty`). A block walk reports its own
    // such writes (`Outcome::context_changed`), which the dispatcher follows
    // with `sync_class`. While it holds still, the live stamp holds still,
    // so `paging::State` need not compare its stamp again.
    selection: crate::vm::invalidation::SelectionSerial,
    // The selection serial right after the last selection and its identity
    // id, when that identity determines the paged proof identity: a complete
    // stamp or a live-segment selection whose class was rederived.
    // `paging::State` maps that id to its identity while the serial holds still.
    complete: Option<(crate::vm::invalidation::SelectionSerial, u64)>,
}

// The identity a selection made holds while the selection serial does
// (`complete`, and `paging::State::synced` beside it); a CR3 load or a
// rollover restarts the identities (xj-zw2.5).
impl crate::vm::invalidation::Assumes for Recent {
    const ASSUMES: crate::vm::invalidation::ClockSet =
        crate::vm::invalidation::ClockSet::of(&[crate::vm::invalidation::Clock::Selection]);
}
pub(super) const SELECTION_STAMPS_ASSUMES: crate::vm::invalidation::ClockSet =
    <Recent as crate::vm::invalidation::Assumes>::ASSUMES;

/// One of the last few retained identities (`Execution::recent`).
#[derive(Clone, Copy)]
struct RecentContext {
    stamp: LegacyContextStamp,
    id: u64,
    // The context epoch of its last use: the least recent entry leaves first.
    epoch: u64,
    // `LegacyContextStamp::quick` of a complete identity; zero for a reduced one.
    quick: u64,
    // The context derived for this identity: a pure function of its fields
    // and class. Reduced selections must rederive the class before reuse.
    context: Option<MachineContext>,
}

struct Block {
    ir: Arc<IrBlock>,
    walk: BlockWalk,
    bytes: Vec<u8>,
}
struct InstructionRetry {
    stamp: LegacyContextStamp,
    ip: u64,
    mxcsr_mode: u32,
    ir: Arc<IrBlock>,
    walk: BlockWalk,
}
#[derive(Clone, Copy)]
enum EventSource {
    SingleStep,
    Irq(u8),
    Exception {
        vector: u8,
        error_code: Option<u32>,
    },
    /// An accepted NMI (spec.md §17.10); `shutdown` when it ends an I80286 or
    /// I80386 shutdown.
    Nmi {
        shutdown: bool,
    },
}
#[derive(Clone, Copy)]
struct PendingEvent {
    irq_consumed: bool,
    /// The unit that raised this single-step trap took a software interrupt
    /// (8086 AP-67 p. A-28; read only with an NMI latched).
    software: bool,
    /// An exception delivered serially after an NMI's delivery faulted: it
    /// carries that NMI's blocking, which ends if this delivery never enters
    /// the guest either (spec.md §17.10).
    after_nmi: bool,
    source: EventSource,
    ip: u32,
    cs: u16,
    /// The return address, CS base and CPL the delivery log records for this
    /// event (spec.md §17.10, Delivery log). It starts as `cs:ip` and the
    /// state around it, and changes only when a fault after a committed task
    /// switch makes the event an exception of the new task: a bus handoff in
    /// the continuation moves `cs:ip` to the new task, not the record.
    origin: Origin,
}

/// The return address a delivery saves, with the CS base and CPL in effect
/// before it (spec.md §17.10, Delivery log).
#[derive(Clone, Copy, Default)]
pub(super) struct Origin {
    cs: u16,
    ip: u32,
    cs_base: u32,
    cpl: u8,
    vm: bool,
}

/// Where the delivery log takes the interrupted registers of a delivery
/// from, when it records them (spec.md §17.10, Delivery log).
#[derive(Clone, Copy)]
pub(super) enum Interrupted {
    /// An 80286/80386 delivery: the copy `interp::legacy::deliver` took when
    /// the delivery began (`SwitchState::regs`).
    Captured,
    /// A twenty-bit delivery, which changes only SP, FLAGS, CS and IP: the
    /// vCPU state with SP before its six-byte frame, and the FLAGS image the
    /// frame holds.
    Frame20 { flags: u16 },
}

// The kind a delivery log records for an event's source. BOUND's #BR is a
// fault that saves BOUND (SDM Vol 3A §7.15, Event 5 p. 7-31).
fn delivery_kind(source: EventSource) -> crate::DeliveryKind {
    match source {
        EventSource::SingleStep => crate::DeliveryKind::Trap,
        EventSource::Irq(_) => crate::DeliveryKind::Irq,
        EventSource::Nmi { .. } => crate::DeliveryKind::Nmi,
        EventSource::Exception { .. } => crate::DeliveryKind::Fault,
    }
}

fn exception_source(exit: &Exit) -> Option<EventSource> {
    let Exit::Exception { vector, .. } = exit else {
        return None;
    };
    let error_code = exit.fault_metadata().and_then(|m| match m.error_code() {
        crate::fault::ErrorCode::Bits { value, .. } => Some(value),
        _ => None,
    });
    Some(EventSource::Exception {
        vector: *vector,
        error_code,
    })
}

fn double_fault(generation: CpuGeneration, first: EventSource, second: EventSource) -> bool {
    let EventSource::Exception { vector: first, .. } = first else {
        return false;
    };
    let EventSource::Exception { vector: second, .. } = second else {
        return false;
    };
    // I286 PRM §9.6.2 p. 9-10 excludes #9 from the first-fault set;
    // I386 PRM §9.8.8 Table 9-3 p. 9-13 includes it as contributory.
    if generation == CpuGeneration::I286 {
        return matches!(first, 0 | 10..=13);
    }
    let contributory = |vector| matches!(vector, 0 | 9..=13);
    (contributory(first) && contributory(second))
        || (first == 14 && (contributory(second) || second == 14))
}

/// Completed event deliveries in a row with no instruction retired between
/// them, at which the run returns `Exit::BudgetExhausted`. Delivery costs no
/// unit (`Vcpu::run_steps`), so a handler whose first instruction faults
/// enters delivery again with nothing retired. It does so until the frames
/// exhaust the stack: an 8086-family stack wraps within its segment and never
/// does (8086 Family UM §2.3 p. 2-12), and a 32-bit stack takes up to
/// 2^32 / 12 frames. The return is at a boundary and resumable; the next run
/// counts afresh. The value is an engine choice (ASSUMED): one boundary takes
/// at most an owned continuation, an NMI, an IRQ and the single-step trap
/// after a unit (spec.md §17.10), so a guest that retires instructions never
/// reaches it. Only the delivery path reads or writes the count.
const DELIVERY_STALL_LIMIT: u32 = 1024;

/// The IP of the IN or OUT whose `Exit::PortIo` ended a walk of the unpaged
/// Checked block `ir` with RIP at `rip`: the instruction that ends there
/// (`exec_port_io` leaves RIP past it). INS and OUTS, which hold RIP, are
/// never in such a block (`checked_ordinary`).
#[cold]
#[inline(never)]
fn checked_port_ip(ir: &IrBlock, rip: u64) -> u64 {
    let mut start = ir.guest_start;
    for op in &ir.ops {
        if let IrOp::InsnStart { guest_addr } = op {
            if *guest_addr == rip && *guest_addr != ir.guest_start {
                return start;
            }
            start = *guest_addr;
        }
    }
    start
}

/// Whether unpaged Checked states lift multi-instruction blocks (xj-to9.103;
/// the test-only one-instruction reference, `Vm::set_checked_blocks_for_test`).
#[inline(always)]
fn checked_blocks(vm: &Vm) -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    return !vm.checked_single;
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        let _ = vm;
        true
    }
}

/// Whether a block can set IF before its last instruction
/// (`device::sets_if_before_last`), for a stop-when-ready run's cap. A
/// singleton has no earlier instruction; ordinary unpaged Flat32 and
/// Segmented blocks hold no op that sets IF. Paged POPF blocks use the scan.
#[inline(always)]
fn may_set_if_before_last(ir: &IrBlock, walk: BlockWalk) -> bool {
    let proven = ir.icount <= 1
        || (matches!(walk, BlockWalk::Direct)
            && ir.legacy_context.is_some_and(|c| {
                matches!(
                    c.segment_class,
                    crate::SegmentClass::Flat32 | crate::SegmentClass::Segmented
                )
            }));
    debug_assert!(
        !proven || !super::device::sets_if_before_last(ir),
        "a block proven not to set IF before its last instruction does"
    );
    !proven && super::device::sets_if_before_last(ir)
}

#[derive(Clone, Copy, Default)]
struct MachineBoundary {
    task_pending: bool,
    single_step: bool,
    one_step: bool,
    service: bool,
    pending_io: bool,
    instruction_retry: bool,
    // After a unit: a queued A20 change, or NMI blocking that an IRET may end
    // (spec.md §17.10). The cold epilogue reads which. The twenty-bit boundary
    // leaves out the NMI term: its models nest NMIs and are never blocked (the
    // assertion in nmi.rs). The slow arm gates its IRET checks
    // (`nmi_after_progress`) on this field, as the fast arm gates its epilogue.
    // An enabled delivery log also sets it (`record_unit`).
    cold_epilogue: bool,
    // The cold epilogue's terms a completed compiled block needs: the A20 and
    // NMI terms, not the delivery log's. The log records a unit's software
    // interrupt, and a compiled block completes only lowered instructions,
    // which never take one (`machine_jit::plain_outcome`); an INT n defers,
    // and the walk that runs it takes the slow arm. So under the log alone a
    // chain starts (decision-31 Q6, amended) and a completion takes the fast
    // arm, as with the log off. A held native entry also sets this call-local
    // flag when its cap or outcome requires dispatcher completion.
    compiled_epilogue: bool,
    irq_pending: bool,
    /// Test-only: which of the single-step run, a queued A20 change, the
    /// stop-when-ready option and an external request (bits 0-3) forced
    /// `one_step`, for the refusal census (`compiled::one_step_class`).
    #[cfg(any(test, feature = "test-hooks"))]
    one_step_why: u8,
}

// Qualified while MachineContext is unchanged. Keeping the Arc prevents
// address reuse; every probe still follows an authoritative VM cache lookup.
// Edited entry, context-changing helpers/events, faults and reset clear it.
// Optimization row: direct proofs.
#[derive(Default)]
struct DirectProofs {
    slots: [Option<(Arc<IrBlock>, BlockWalk)>; 8],
}
type LiftedDirect = (Arc<IrBlock>, Option<Arc<crate::cache::MachineLiftImage>>);
impl DirectProofs {
    fn slot(ip: u64) -> usize {
        ((ip ^ (ip >> 4)) & 7) as usize
    }
    fn get(&self, ir: &Arc<IrBlock>, ip: u64) -> Option<BlockWalk> {
        self.slots[Self::slot(ip)]
            .as_ref()
            .filter(|(known, _)| Arc::ptr_eq(known, ir))
            .map(|(_, walk)| *walk)
    }
    fn insert(&mut self, ir: &Arc<IrBlock>, ip: u64) -> BlockWalk {
        let walk = BlockWalk::for_ir::<false>(ir);
        self.slots[Self::slot(ip)] = Some((Arc::clone(ir), walk));
        walk
    }
    fn clear(&mut self) {
        self.slots = Default::default();
    }
}

struct MachineSource {
    image: Option<Arc<crate::cache::MachineLiftImage>>,
}

struct ProofImages<'a> {
    flat32: &'a flat32::State,
    paging: Option<&'a paging::State>,
    links: &'a links::Links,
}
impl ProofImages<'_> {
    #[cold]
    fn source(
        &self,
        vm: &Vm,
        cpu: &CpuState,
        context: MachineContext,
        ir: &Arc<IrBlock>,
        generation: crate::vm::invalidation::SourceGeneration,
    ) -> Option<MachineSource> {
        let owned = if context.paging_enabled {
            self.paging.is_some_and(|state| state.holds(ir))
        } else if context.segment_class != crate::SegmentClass::Direct {
            self.flat32.holds(ir)
                || self
                    .links
                    .flat_proves(ir, self.flat32.version(), generation)
        } else {
            let physical = crate::legacy::physical_span(
                cpu,
                crate::legacy::physical_mask(context.generation),
                u64::from(cpu.legacy.segments[SegmentId::Cs as usize].base) + ir.guest_start,
                1,
            )
            .0;
            vm.cache.shared_machine_proof(
                CodeShape::live(context, cpu, vm.legacy_model).direct_key(physical),
                ir,
                generation,
            )
        };
        owned.then(|| MachineSource {
            image: self.image(vm, cpu, context, ir),
        })
    }

    #[cold]
    fn image(
        &self,
        vm: &Vm,
        cpu: &CpuState,
        context: MachineContext,
        ir: &Arc<IrBlock>,
    ) -> Option<Arc<crate::cache::MachineLiftImage>> {
        if context.paging_enabled {
            return self.paging?.image(ir);
        }
        if context.segment_class != crate::SegmentClass::Direct {
            return self.flat32.image(ir);
        }
        let physical = crate::legacy::physical_span(
            cpu,
            crate::legacy::physical_mask(context.generation),
            u64::from(cpu.legacy.segments[SegmentId::Cs as usize].base) + ir.guest_start,
            1,
        )
        .0;
        let key = CodeShape::live(context, cpu, vm.legacy_model).direct_key(physical);
        // A Direct claim requires the registered shared proof. Private links
        // name a proof-map version, so a valid link's map still owns its image.
        // An invalidated or evicted source must relift before it can request.
        vm.cache.shared_machine_image(key, ir)
    }
}
impl Vcpu {
    #[cold]
    #[inline(never)]
    fn enable_machine_images(&mut self, vm: &Vm) {
        let execution = self.legacy_execution.as_mut().unwrap();
        let state = execution.machine_jit.compiling.as_deref_mut().unwrap();
        if state.images_enabled {
            return;
        }
        state.images_enabled = true;
        execution.direct_proofs.clear();
        execution.flat32.prepare_images(vm);
        if let Some(paging) = &mut execution.paging {
            paging.prepare_images(vm);
        }
    }
}
// SDM Vol 2B §4.3 REPE/REPZ p. 4-565 and REPNE/REPNZ p. 4-567:
// comparison faults restore the flags from before the repeated instruction,
// while the completed count/indices remain committed across host step slices.
struct RepFlags {
    ir: Arc<IrBlock>,
    stamp: LegacyContextStamp,
    cursor: [u64; 4],
    flags: crate::state::Flags,
    system_flags: u64,
    origin: crate::state::Flags,
    retired: u64,
}

impl RepFlags {
    fn cursor(cpu: &CpuState) -> [u64; 4] {
        [cpu.gpr[1], cpu.gpr[6], cpu.gpr[7], cpu.gpr[0]]
    }
    /// Whether `ir` holds the repeated instruction this record follows.
    ///
    /// SDM Vol 2B §4.3 REP/REPE/REPNE: an interrupted repeat resumes by
    /// executing the instruction at the same CS:EIP again, with the count and
    /// indices its completed iterations committed. A host step slice is no
    /// architectural event, so the instruction in progress is the one decoded
    /// at that address, not one lift of it: each vCPU, the dispatcher and a
    /// chain descriptor may hold their own block for the same bytes. Its
    /// identity is the decoded instruction (address, length, string op with
    /// its prefixes, decode context), not the block's allocation. As for the
    /// 8086 restart pair (`rep_restart20`), a rewrite that decodes to another
    /// instruction starts a new operation; one of the same bytes keeps it.
    /// The rest of the test is the caller's: no instruction retired since the
    /// record (`retired`), CS:EIP, the cursor and flags its last iteration
    /// left, and the whole context stamp (segments, CR0, CR3, CPL, A20). So an
    /// interrupt, another instruction, or a completed repeat that runs again
    /// from its start always opens a new record.
    fn same_instruction(&self, ir: &IrBlock) -> bool {
        std::ptr::eq(Arc::as_ptr(&self.ir), ir)
            || rep_instruction(&self.ir).is_some_and(|a| rep_instruction(ir) == Some(a))
    }
    fn matches(&self, cpu: &CpuState, model: LegacyCpuModel, retired: u64) -> bool {
        self.retired == retired
            && self.ir.guest_start == cpu.rip
            && self.cursor == Self::cursor(cpu)
            && self.flags == cpu.flags
            && self.system_flags == cpu.rflags_system
            && self.stamp.matches(cpu, model)
    }
}

/// The decoded identity of a block's first instruction where it is a string
/// op (`RepFlags::same_instruction`): its address and length, the decode
/// context, and the string op with its kind, repeat, element size, address
/// size and source segment.
type RepInstruction = (
    u64,
    u64,
    Option<crate::legacy::MachineContext>,
    std::mem::Discriminant<crate::ir::StrOp>,
    std::mem::Discriminant<crate::ir::RepKind>,
    u8,
    u8,
    crate::legacy::SegmentId,
);

fn rep_instruction(ir: &IrBlock) -> Option<RepInstruction> {
    // The first instruction's ops: up to the next instruction start, whether
    // or not the block opens with one.
    let leading = usize::from(matches!(ir.ops.first(), Some(IrOp::InsnStart { .. })));
    let mut starts = 0;
    let mut end = ir.guest_start.wrapping_add(u64::from(ir.guest_len));
    let mut string = None;
    for op in &ir.ops {
        match op {
            IrOp::InsnStart { guest_addr } => {
                starts += 1;
                if starts > leading {
                    end = *guest_addr;
                    break;
                }
            }
            IrOp::Legacy(crate::legacy::LegacyOp::String {
                kind,
                elem,
                rep,
                address_bits,
                source,
            }) if string.is_none() => {
                string = Some((
                    std::mem::discriminant(kind),
                    std::mem::discriminant(rep),
                    *elem,
                    *address_bits,
                    *source,
                ));
            }
            _ => {}
        }
    }
    let (kind, rep, elem, address_bits, source) = string?;
    Some((
        ir.guest_start,
        end.wrapping_sub(ir.guest_start),
        ir.legacy_context,
        kind,
        rep,
        elem,
        address_bits,
        source,
    ))
}

// 8086 Family UM §2.7 p. 2-42 (NEC V20/V30 UM §6 p. 6-4 for three prefixes):
// an interrupt taken inside a repeated string saves the restart IP of its kept
// prefixes. The owner/restart pair of the string at CS:IP (`rep_restart20`) is
// keyed on that instruction and on the inputs its next element reads, at their
// read widths, as the U3 ENTER identity contract keys an attempt (xj-50w.15): a
// host change of the instruction bytes there, or a host edit of one of those
// inputs, between runs starts a new operation at that address, which an
// interrupt then names by its first prefix; an edit of a register the string
// does not read, or a write of the same bytes, keeps the pair. Only the host
// edits between runs, so when a run returns with a pair pending its string's
// bytes (prefixes and opcode, as lifted), inputs and registers are recorded,
// and the next run with a budget compares them with guest memory at CS:IP and
// the registers; the dispatcher's per-block code is unchanged.
//
// The inputs (UM §2.7 Table 2-13 p. 2-40, pp. 2-42–43): CX and DF; SI and the
// source segment for MOVS, LODS and CMPS; DI and ES for MOVS, STOS, CMPS and
// SCAS; AL or AX as the STOS source and SCAS value. ZF "does not need to be
// initialized" (p. 2-42), so it is not an input.
#[derive(Clone, Copy, Default)]
struct RepInputs20 {
    registers: [u16; 9],
    // The registers the string reads (its description) and its bytes from
    // the first prefix through the opcode.
    mask: [u16; 9],
    bytes: [u8; 15],
    len: u8,
}
impl RepInputs20 {
    // CX, DF, SI, DI, AX and the DS, ES, SS and CS selectors.
    fn registers(cpu: &CpuState) -> [u16; 9] {
        [
            cpu.gpr[1] as u16,
            u16::from(cpu.flags.df),
            cpu.gpr[6] as u16,
            cpu.gpr[7] as u16,
            cpu.gpr[0] as u16,
            cpu.ds,
            cpu.es,
            cpu.ss,
            cpu.cs,
        ]
    }
    // The registers `string` reads. Twenty-bit port strings lower to
    // `IrOp::PortString` and never own a pair.
    fn mask(string: &crate::legacy::LegacyOp) -> [u16; 9] {
        use crate::ir::StrOp::*;
        let crate::legacy::LegacyOp::WrappedString {
            kind, elem, source, ..
        } = string
        else {
            unreachable!("a REP owner/restart pair belongs to a WrappedString")
        };
        let source_read = matches!(kind, Movs | Lods | Cmps);
        let destination_read = matches!(kind, Movs | Stos | Cmps | Scas);
        let value = match kind {
            Stos | Scas if *elem == 1 => 0xff,
            Stos | Scas => 0xffff,
            _ => 0,
        };
        let on = |read: bool| if read { 0xffff } else { 0 };
        let segment = |id: SegmentId| on(source_read && *source == id);
        [
            0xffff,
            0xffff,
            on(source_read),
            on(destination_read),
            value,
            segment(SegmentId::Ds),
            on(destination_read) | segment(SegmentId::Es),
            segment(SegmentId::Ss),
            segment(SegmentId::Cs),
        ]
    }
    // The code byte at CS:offset, read as the twenty-bit fetch reads it.
    fn code_byte(vm: &Vm, cs: u16, offset: u16) -> Option<u8> {
        let mut byte = [0];
        let physical = ((u64::from(cs) << 4) + u64::from(offset)) & 0xfffff;
        vm.mem.fetch_code(physical, &mut byte).ok().map(|_| byte[0])
    }
    // Record the pair's string at run exit: its block's string, with the
    // bytes it was lifted from (`LegacyOp::WrappedString::code`), not a read
    // of guest memory. Pending code writes are applied to the cache first
    // (`handle_smc`). A write after the lift whose notice this drain sees has
    // removed the block, so the pair is dropped here. Any other write, one
    // whose notice comes later included, leaves guest memory different from
    // those bytes at the next entry, which drops the pair there; no order of
    // the reads in this function matters. A string the cache no longer holds
    // (a concurrent code write or eviction), or one longer than fifteen bytes,
    // is not recorded, and the caller drops the pair.
    fn record(&mut self, vm: &Vm, cpu: &CpuState, word: &AtomicU64, pair: (u16, u16, u16)) -> bool {
        let (cs, owner, restart) = pair;
        vm.handle_smc(word);
        let physical = ((u64::from(cs) << 4) + u64::from(owner)) & 0xfffff;
        let key = BlockKey::machine_direct(physical, cpu.mxcsr, false);
        let Some(CachedBlock::Interpreted(ir)) = vm.cache.get_for_dispatch(key, false) else {
            return false;
        };
        let string = ir.ops.iter().find_map(|op| match op {
            IrOp::Legacy(
                op @ crate::legacy::LegacyOp::WrappedString {
                    rep, restart_ip, ..
                },
            ) if !matches!(rep, crate::ir::RepKind::None) && *restart_ip == restart => Some(op),
            _ => None,
        });
        let Some(string @ crate::legacy::LegacyOp::WrappedString { code, code_len, .. }) =
            string.filter(|_| ir.guest_start == u64::from(owner))
        else {
            return false;
        };
        if *code_len == 0 {
            return false;
        }
        self.registers = Self::registers(cpu);
        self.mask = Self::mask(string);
        self.bytes = *code;
        self.len = *code_len;
        true
    }
    // Whether the host changed the recorded string or one of its inputs.
    fn edited(&self, vm: &Vm, cpu: &CpuState, cs: u16, owner: u16) -> bool {
        let registers = Self::registers(cpu);
        (0..9).any(|i| (registers[i] ^ self.registers[i]) & self.mask[i] != 0)
            || (0..self.len).any(|i| {
                Self::code_byte(vm, cs, owner.wrapping_add(u16::from(i)))
                    != Some(self.bytes[usize::from(i)])
            })
    }
}

const HANDOFF_DEBUG: u8 = 1;
const HANDOFF_NUMERIC: u8 = 2;

pub(super) struct Execution {
    owner_id: u64,
    context_epoch: u64,
    context_id: u64,
    // The identity the next new context receives; restarts only with a
    // translation flush (`invalidate_translations`).
    next_context_id: u64,
    stamp: Option<LegacyContextStamp>,
    validated: Option<(LegacyContextStamp, MachineContext, u64)>,
    // The validated stamp covers every selector and the effective A20 line.
    validated_direct_bus: bool,
    /// The selected identity is an unpaged Checked one
    /// (`LegacyContextStamp::reduced`), kept by `sync_class` (xj-to9.103).
    checked_reduced: bool,
    contexts: EngineMap<LegacyContextStamp, RetainedContext>,
    blocks: EngineMap<LegacyBlockKey, Block>,
    instruction_retry: Option<InstructionRetry>,
    // Immutable one-instruction slices of recently exiting source blocks,
    // keyed by the source block and the instruction; never fetch proofs.
    retry_slices: Box<RetrySlices>,
    rep_flags: Option<Box<RepFlags>>,
    rep_restart20: Option<(u16, u16, u16)>,
    rep_inputs20: RepInputs20,
    /// NEC V20/V30 8080-mode hand-back state (decision-23 C4a): an ED
    /// escape at CS:IP, an 8080 refusal at CS:IP with its opcode, and the
    /// reason MD became 0 in the current call. Valid only while CS:IP match.
    pub(super) nec_escape: Option<(u16, u16)>,
    pub(super) nec_refusal: Option<(u16, u16, u8)>,
    pub(super) nec_entry: Option<crate::I8080Entry>,
    task_switch: crate::interp::legacy::tasks::SwitchState,
    #[cfg(test)]
    lifts: u64,
    // Accepted event delivery can itself hand off an MMIO transfer. Its retry
    // must complete before executing the interrupted instruction (decision-16 §3).
    event_retry: Option<PendingEvent>,
    // Port/numeric handoffs precede the post-instruction trap. External
    // routing shares the service load; Internal does not add a boundary check.
    handoff_service: u8,
    shutdown: bool,
    pub(super) pending_a20_enabled: Option<bool>,
    direct_proofs: DirectProofs,
    // Optimization row: SMC retained pages.
    smc_pages: Vec<u64>,
    // The retired count at the latest code drop each page of `smc_pages`
    // took part in, for its expiry (`SMC_PAGE_WINDOW`).
    smc_dropped: Vec<(u64, u64)>,
    // A drain that a publication of finished background compiles made at
    // the top of this turn dropped translations (`compiled::drain`): it
    // re-raises the turn's code notice, and the dispatcher's own drain,
    // which then drops nothing itself, counts the drop.
    drain_dropped: bool,
    // `resolve` relifted a Checked block whose bytes changed under it: a
    // rewrite of an instruction a retained page runs, which moves that
    // page's stamp at its next check (`smc_page_current`).
    checked_rewrite: bool,
    // Twenty-bit blocks of `smc_pages`, outside the shared cache.
    retained20: super::i8086::RetainedBlocks,
    last_direct_fetch: Option<u64>,
    // `Vcpu::delivery_stalled`: the retired count at the last completed
    // delivery, and the deliveries completed since it last moved.
    stall_retired: u64,
    stall_count: u32,
    paging: Option<Box<paging::State>>,
    flat32: flat32::State,
    // Successor links (`links.rs`).
    links: Box<links::Links>,
    // Compiled Machine units and their counters (`compiled.rs`, decision-29).
    machine_jit: Box<compiled::State>,
    event_owner: Option<crate::interp::legacy::tasks::Owner>,
    // The last few retained identities, each with the epoch of its last use:
    // segment reloads and far transfers alternate between them without
    // hashing or building the stamp. Entries stay in their slots; the one
    // with the oldest epoch leaves first. Every entry names a live member of
    // `contexts`; its epoch returns to the LRU when it leaves this list.
    // Boxed, off the dispatcher's hot fields.
    recent: Box<Recent>,
    // Test-only: an event to fire at a link consultation of this IP, inside
    // a run, with the bytes it wrote (`Vcpu::event_at_for_test`).
    #[cfg(feature = "test-hooks")]
    event_at: Option<(u64, Option<crate::vm::invalidation::Event>, u64, u64)>,
}
impl Execution {
    pub(super) fn operand_view_address(&mut self) -> usize {
        std::ptr::addr_of_mut!(self.machine_jit.view) as usize
    }

    pub(super) fn device_event(&self) -> Option<crate::DeviceEvent> {
        let event = self.event_retry?;
        let (vector, error_code) = match event.source {
            EventSource::SingleStep => (1, None),
            EventSource::Irq(vector) => (vector, None),
            EventSource::Nmi { .. } => (2, None),
            EventSource::Exception { vector, error_code } => (vector, error_code),
        };
        Some(crate::DeviceEvent {
            vector,
            kind: delivery_kind(event.source),
            saved_cs: event.cs,
            saved_ip: event.ip,
            error_code,
        })
    }

    pub(super) fn new() -> Self {
        static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);
        let owner_id = NEXT_OWNER
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .expect("legacy owner identities exhausted");
        Self {
            owner_id,
            context_epoch: 0,
            context_id: 0,
            next_context_id: 0,
            stamp: None,
            validated: None,
            validated_direct_bus: false,
            checked_reduced: false,
            contexts: EngineMap::default(),
            recent: Box::default(),
            blocks: EngineMap::default(),
            instruction_retry: None,
            retry_slices: Box::default(),
            rep_flags: None,
            rep_restart20: None,
            rep_inputs20: RepInputs20::default(),
            nec_escape: None,
            nec_refusal: None,
            nec_entry: None,
            task_switch: Default::default(),
            #[cfg(test)]
            lifts: 0,
            event_retry: None,
            event_owner: None,
            handoff_service: 0,
            shutdown: false,
            pending_a20_enabled: None,
            direct_proofs: DirectProofs::default(),
            smc_pages: Vec::new(),
            smc_dropped: Vec::new(),
            drain_dropped: false,
            checked_rewrite: false,
            retained20: Default::default(),
            last_direct_fetch: None,
            stall_retired: 0,
            stall_count: 0,
            paging: None,
            flat32: flat32::State::default(),
            links: Box::default(),
            machine_jit: Box::default(),
            #[cfg(feature = "test-hooks")]
            event_at: None,
        }
    }
    /// Test-only: deliver `event` to this vCPU's converted invalidation
    /// owners alone (the paging TLB, the code lifetime of its compiled
    /// runs, the selection and links, the proof maps), not to the state
    /// around them.
    #[cfg(feature = "test-hooks")]
    pub(super) fn deliver_for_test(&mut self, event: crate::vm::invalidation::Event) {
        if let Some(state) = self.paging.as_mut() {
            state.tlb.get_mut().on(event);
            state.proof_map_on_for_test(event);
        }
        self.flat32.proof_map_on_for_test(event);
        if let Some(lifetime) = self.machine_jit.lifetime_for_test() {
            lifetime.on(event);
        }
        self.on(event);
    }
    /// Test-only: the event of `event_at`, at its link consultation: the
    /// counts are marked first (`invalidation::mark`).
    #[cfg(feature = "test-hooks")]
    #[cold]
    pub(super) fn fire_event_at(&mut self, vm: &Vm) {
        let Some((_, event, lo, hi)) = self.event_at.take() else {
            return;
        };
        crate::vm::invalidation::mark(true);
        if let Some(event) = event {
            vm.deliver_event_for_test(event, lo, hi);
            self.deliver_for_test(event);
        }
    }
    // Whether deliveries copy the registers they begin with for the delivery
    // log (`DeliveryLogOptions::registers`; spec.md §17.10, Delivery log).
    // A delivery already under way when this changes took no copy, and
    // records none.
    pub(super) fn set_record_regs(&mut self, record: bool) {
        self.task_switch.record_regs = record;
        self.task_switch.regs = None;
    }
    pub(super) fn reset_execution_state(&mut self) {
        self.event_retry = None;
        self.event_owner = None;
        self.rep_flags = None;
        self.rep_restart20 = None;
        self.nec_escape = None;
        self.nec_refusal = None;
        self.nec_entry = None;
        self.task_switch.reset();
        self.handoff_service &= !HANDOFF_DEBUG;
        self.shutdown = false;
        self.instruction_retry = None;
        self.retry_slices.clear();
        self.direct_proofs.clear();
        if let Some(state) = self.machine_jit.compiling.as_deref_mut() {
            state.clear_direct_images();
        }
        self.smc_pages.clear();
        self.smc_dropped.clear();
        self.drain_dropped = false;
        self.checked_rewrite = false;
        self.retained20.clear();
        self.last_direct_fetch = None;
        self.stall_count = 0;
        self.on(crate::vm::invalidation::Event::Restore);
        if let Some(paging) = &mut self.paging {
            paging.end_transactions();
        }
    }
    /// A code drop drained while `page` held the last Direct fetch or the
    /// next one (`smc_pages`), at retired count `retired`.
    #[cold]
    #[inline(never)]
    fn note_smc_page(&mut self, page: u64, retired: u64) {
        if !self.smc_pages.contains(&page) {
            let evicted = self.smc_pages.len() == 16;
            if evicted {
                self.smc_pages.remove(0);
            }
            self.smc_pages.push(page);
            let pages = &self.smc_pages;
            self.smc_dropped.retain(|(p, _)| pages.contains(p));
            #[cfg(any(test, feature = "test-hooks"))]
            if let Some(census) = self.machine_jit.smc_census() {
                census.insert(page, evicted);
            }
        } else {
            #[cfg(any(test, feature = "test-hooks"))]
            if let Some(census) = self.machine_jit.smc_census() {
                census.refreshed += 1;
            }
        }
        match self.smc_dropped.iter_mut().find(|(p, _)| *p == page) {
            Some(entry) => entry.1 = retired,
            None => self.smc_dropped.push((page, retired)),
        }
    }

    /// A drained code drop at retired count `retired` in a run that compiles
    /// (xj-to9.106), the next fetch at `page`: the last Direct fetch's page
    /// and `page` enter `smc_pages` or move their stamps; after a turn on a
    /// retained page (no last Direct fetch), only `page`'s stamp moves.
    #[cold]
    #[inline(never)]
    fn note_smc_drop(&mut self, page: u64, retired: u64) {
        // This bounded page hint is only a lowering choice. Precise source
        // invalidation and byte revalidation remain authoritative.
        if let Some(last) = self.last_direct_fetch {
            for page in [last >> crate::memory::CODE_PAGE_BITS, page] {
                self.note_smc_page(page, retired);
            }
        } else {
            self.refresh_smc_page(page, retired);
        }
    }

    /// A rewrite of retained `page`, or a code drop while it ran, at retired
    /// count `retired`: its stamp moves, so a page its own code keeps
    /// rewriting stays retained; a page off the list is left off.
    #[cold]
    #[inline(never)]
    fn refresh_smc_page(&mut self, page: u64, retired: u64) {
        if self.smc_pages.contains(&page) {
            self.note_smc_page(page, retired);
        }
    }

    /// Whether the retained Direct page `page` of `smc_pages` still holds
    /// its one-instruction lowering at retired count `retired` (xj-to9.106):
    /// a page whose latest code drop is `SMC_PAGE_WINDOW` retired
    /// instructions old leaves `smc_pages`, and its code takes the
    /// multi-instruction walk again, whose blocks a later rewrite drops and
    /// so retains the page anew. A retained page lifts no shared block, so
    /// its own rewrites move its stamp through `refresh_smc_page`: a drop
    /// while it runs, or a relift of a Checked block whose bytes changed
    /// (`checked_rewrite`), which this check takes. Only runs that compile
    /// check (the dispatcher); a page retained outside one gets its stamp
    /// at its first check.
    #[cold]
    #[inline(never)]
    fn smc_page_current(&mut self, page: u64, retired: u64) -> bool {
        if std::mem::take(&mut self.checked_rewrite) {
            self.refresh_smc_page(page, retired);
        }
        let Some(&(_, at)) = self.smc_dropped.iter().find(|(p, _)| *p == page) else {
            self.smc_dropped.push((page, retired));
            return true;
        };
        if retired.wrapping_sub(at) < SMC_PAGE_WINDOW {
            return true;
        }
        self.smc_pages.retain(|p| *p != page);
        self.smc_dropped.retain(|(p, _)| *p != page);
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(census) = self.machine_jit.smc_census() {
            census.release(page);
        }
        false
    }

    fn retry_slice(&mut self, ir: &Arc<IrBlock>, ip: u64) -> Arc<IrBlock> {
        self.retry_slices.get(ir, ip)
    }
    #[inline(always)]
    fn validated_context(&self, cpu: &CpuState, model: LegacyCpuModel) -> Option<MachineContext> {
        // A retained namespace can change while execution returns to the same CPU inputs.
        let (stamp, context, epoch) = self.validated.as_ref()?;
        (*epoch == self.context_epoch && stamp.matches(cpu, model)).then_some(*context)
    }
    pub(super) fn is_shutdown(&self) -> bool {
        self.shutdown
    }
    pub(super) fn task_switch_pending(&self) -> bool {
        self.task_switch.context().is_some()
    }
    pub(super) fn has_continuation(&self) -> bool {
        self.instruction_retry.is_some()
            || self.event_retry.is_some()
            || self.task_switch.context().is_some()
    }
    /// A held single-step trap or an event continuation awaits delivery.
    pub(super) fn event_waiting(&self) -> bool {
        self.debug_handoff_pending() || self.event_retry.is_some()
    }
    /// Private state a fork or registration change would lose: an accepted
    /// event's continuation, a task switch's context or a held single-step trap.
    pub(super) fn device_outstanding(&self) -> bool {
        self.event_retry.is_some()
            || self.task_switch.context().is_some()
            || self.debug_handoff_pending()
    }
    pub(super) fn debug_handoff_pending(&self) -> bool {
        self.handoff_service & HANDOFF_DEBUG != 0
    }
    #[cold]
    #[inline(never)]
    fn invalidate_translations(&mut self) {
        // Paged links name the paging state's independent identity.
        self.links.invalidate_unpaged();
        self.retry_slices.clear();
        // The paged proofs keep their own identities: a CR3 load flushed
        // the paged TLB where it executed (`execute_paged`), once; only the
        // ids this restarts must leave the paged recent entries (xj-to9.70).
        self.context_dirty();
        if let Some(paging) = &mut self.paging {
            paging.forget_dispatch_ids();
        }
        self.forget_paged_selection();
        self.direct_proofs.clear();
        self.blocks.clear();
        // A census of the unpaged map (test-hooks) counts across the reset.
        #[cfg(feature = "test-hooks")]
        let census = self.flat32.take_census_state();
        self.flat32 = flat32::State::default();
        #[cfg(feature = "test-hooks")]
        self.flat32.adopt_census(census);
        self.contexts.clear();
        self.next_context_id = 0;
        self.recent.slots = [None; RECENT_CONTEXTS];
        self.stamp = None;
        self.checked_reduced = false;
        self.validated = None;
    }
    #[cold]
    #[inline(never)]
    pub(super) fn invalidate_paging(&mut self) {
        self.on(crate::vm::invalidation::Event::Restore);
    }
    /// The execution state's invalidation entry point (xj-zw2.5,
    /// `vm::invalidation`): what `event` does to the dispatcher's selection
    /// (clock X: the selection serial, the context epoch and the identities
    /// they select), then to the successor links (`Links::on`, clock R).
    /// Every event has an arm; only the arms of events whose clocks include
    /// `Clock::Selection` move the serial, the epoch or the identity
    /// counter, which debug builds check. The selection's own steps
    /// (`sync_class`, `reselect_recent`, the retained loads) move the serial
    /// and the epoch where they select, and an epoch rollover restarts the
    /// identities (`advance_epoch`): none of them is an event. The proof
    /// maps advance their versions themselves (`ProofMap::on`). With a
    /// constant event `on` folds to the calls of its arm.
    #[inline(always)]
    pub(super) fn on(&mut self, event: crate::vm::invalidation::Event) {
        use crate::vm::invalidation::Event;
        #[cfg(debug_assertions)]
        let before = (
            self.recent.selection,
            self.context_epoch,
            self.next_context_id,
        );
        match event {
            // A stamped input written outside a block walk, or one a walk
            // reported (`Outcome::context_changed`): the reselection
            // compares the stamp again.
            Event::Selection | Event::PagingControl => self.context_dirty(),
            // Decision-18 §3: a CR3 load, equal values included, restarts
            // every identity; the paged TLB flushed where it executed.
            Event::Cr3Load => self.invalidate_translations(),
            // The selection names the effective line, and no reselection
            // follows (a device handler, an interruption point).
            Event::A20 => {
                self.context_dirty();
                self.forget_segment_classes();
            }
            // A reset, a restore or the embedder's invalidation: the paging
            // state's identities, proofs and TLB go, and every link.
            Event::Restore => {
                self.context_dirty();
                self.forget_paged_selection();
                if let Some(paging) = &mut self.paging {
                    paging.invalidate(Event::Restore);
                }
            }
            // The paging state compares the mapping identity at its next
            // reconcile (`paging::State::reconcile`), and the run's first
            // selection is forced (`legacy_context_for_run`).
            Event::Map | Event::Unmap | Event::RunBoundary => {}
            // Bytes and translations: proofs and links compare the source
            // and TLB generations where they are used.
            Event::CodeStore
            | Event::HostWrite
            | Event::LivePatch
            | Event::Promotion
            | Event::Demotion
            | Event::Invlpg { .. } => {}
            // Compiled units and a proof map's own eviction select nothing.
            Event::UnitPublish
            | Event::UnitSuspend
            | Event::UnitRevive
            | Event::UnitRetire
            | Event::ProofEviction => {}
        }
        #[cfg(debug_assertions)]
        debug_assert!(
            crate::vm::invalidation::clocks(event).has(crate::vm::invalidation::Clock::Selection)
                || (
                    self.recent.selection,
                    self.context_epoch,
                    self.next_context_id
                ) == before,
            "{event:?} advanced the selection clock its table entry omits"
        );
        self.links.on(event);
    }
    /// An ordinary turn under an unpaged Checked identity (xj-to9.103): its
    /// multi-instruction proof, lifted as Segmented's are (`resolve_flat32`).
    /// None for a turn that keeps the one-instruction blocks: a retry, a
    /// task continuation, the test-only reference, or a turn the dispatcher
    /// resolves with another class. Out of line, and reached only under such
    /// an identity (`checked_reduced`), so Direct, Flat32 and Segmented turns
    /// run none of it.
    #[cold]
    #[inline(never)]
    fn resolve_checked<const KIND: u8>(
        &mut self,
        vm: &Vm,
        cpu: &CpuState,
        model: LegacyCpuModel,
        context: MachineContext,
        exit_word: &AtomicU64,
    ) -> Option<Result<(Arc<IrBlock>, BlockWalk), Exit>> {
        (KIND == MACHINE_DISPATCH
            && context.segment_class == crate::SegmentClass::Checked
            && self.checked_turn(vm))
        .then(|| self.resolve_flat32(vm, cpu, model, context, exit_word))
    }
    /// Whether a turn resolved with the Checked class lifts a
    /// multi-instruction proof (xj-to9.103): the selected identity is an
    /// unpaged Checked one (`LegacyContextStamp::reduced`), and no
    /// instruction retry or task continuation is open.
    #[inline(always)]
    fn checked_turn(&self, vm: &Vm) -> bool {
        debug_assert_eq!(
            self.checked_reduced,
            self.stamp
                .as_ref()
                .is_some_and(|s| s.state.cr2 == 1 + crate::SegmentClass::Checked as u32)
        );
        self.checked_reduced
            && self.instruction_retry.is_none()
            && self.task_switch.context().is_none()
            && checked_blocks(vm)
    }
    /// Test-only: select the complete stamp of `cpu` as a Checked identity,
    /// as `sync_class` did for every Checked state before xj-to9.103: the
    /// retained-context table of decision-20, whatever the state's class.
    /// An unpaged Checked state's own identity is reduced
    /// (`LegacyContextStamp::reduced`).
    #[cfg(test)]
    fn sync(&mut self, cpu: &CpuState, model: LegacyCpuModel, force: bool) {
        self.context_dirty();
        self.select_complete(cpu, model, force, crate::SegmentClass::Checked);
        self.checked_reduced = false;
        self.recent.complete = Some((self.recent.selection, self.context_id));
    }
    /// A write of a stamped field outside a block walk, or a state the
    /// engine did not watch (a run entry): advance the selection serial, so
    /// the next paged resolve compares the paging identity again (xj-to9.59).
    #[inline(always)]
    pub(super) fn context_dirty(&mut self) {
        self.recent.selection = self.recent.selection.next();
    }
    /// The selection serial and an id that determines the paged proof
    /// identity while that serial holds still, if one is selected.
    pub(super) fn paging_selection(
        &self,
    ) -> (crate::vm::invalidation::SelectionSerial, Option<u64>) {
        (
            self.recent.selection,
            self.recent
                .complete
                .filter(|&(serial, _)| serial == self.recent.selection)
                .map(|(_, id)| id),
        )
    }

    fn sync_class(
        &mut self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        force: bool,
        class: crate::SegmentClass,
    ) {
        self.context_dirty();
        if LegacyContextStamp::reduced(cpu, class) {
            self.recent.complete = None;
            self.select_reduced(cpu, model, force, class);
            self.checked_reduced = class == crate::SegmentClass::Checked;
        } else {
            self.select_complete(cpu, model, force, class);
            self.checked_reduced = false;
            let complete = !matches!(
                class,
                crate::SegmentClass::Direct | crate::SegmentClass::Flat32
            );
            self.recent.complete = complete.then_some((self.recent.selection, self.context_id));
        }
    }
    #[inline(always)]
    fn select_reduced(
        &mut self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        force: bool,
        class: crate::SegmentClass,
    ) {
        // A reduced identity is compared with the recent ones before it
        // is built (`is_reduced_identity`): a hit takes the recent path
        // without building the stamp.
        if let Some(slot) = self.recent.slots.iter().position(|r| {
            r.as_ref()
                .is_some_and(|r| r.stamp.is_reduced_identity(cpu, model, class))
        }) {
            if self.resync_recent(slot, force) {
                return;
            }
        }
        let stamp = LegacyContextStamp::reduced_identity(cpu, model, class);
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
    fn select_complete(
        &mut self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        force: bool,
        class: crate::SegmentClass,
    ) {
        // A complete identity is compared with the live state where it is
        // kept, its `quick` word first, and built only when no retained
        // recent identity is it (xj-to9.59).
        let quick = LegacyContextStamp::quick(cpu);
        let same = self.recent.quick == quick
            && self
                .stamp
                .as_ref()
                .is_some_and(|s| s.is_identity_of(cpu, model));
        #[cfg(feature = "test-hooks")]
        if !same {
            diag::note_context(diag::ContextNote::Switch);
        }
        if same && !force {
            return;
        }
        // A rollover flushes every identity, the last one's too.
        let flushed = self.advance_epoch();
        let same = same && !flushed;
        // Decision-18 §3 guard dimensions remain complete. Stable identities
        // implement the accepted transition-cost contract: returning to an
        // identical context reuses its IR instead of discarding other modes.
        // Fetch still revalidates bytes, mappings and policy on every entry.
        if class == crate::SegmentClass::Direct {
            // Direct states do not consume decision-20's Checked LRU slots.
            self.context_id = u64::MAX;
            if same {
                return;
            }
        } else {
            // The last identity, unless Direct, is a recent one: found by
            // its id. Any other is compared.
            let current = self.context_id;
            let slot = if same && current != u64::MAX {
                self.recent
                    .slots
                    .iter()
                    .position(|r| r.as_ref().is_some_and(|r| r.id == current))
            } else {
                self.recent.slots.iter().position(|r| {
                    r.as_ref()
                        .is_some_and(|r| r.quick == quick && r.stamp.is_identity_of(cpu, model))
                })
            };
            if let Some(slot) = slot {
                self.context_id = self.use_recent(slot);
                if !same {
                    self.stamp = Some(self.recent.slots[slot].as_ref().unwrap().stamp);
                    self.recent.quick = quick;
                }
                return;
            }
        }
        // A last identity selected as Direct may be retained as well.
        let stamp = match self.stamp {
            Some(stamp) if same => stamp,
            _ => LegacyContextStamp::new(cpu, model),
        };
        if class != crate::SegmentClass::Direct {
            self.context_id = self.enter_context(stamp, quick);
        }
        self.stamp = Some(stamp);
        self.recent.quick = quick;
    }
    // Advances the context epoch; at its rollover, flushes every identity
    // (`invalidate_translations`) and returns true.
    fn advance_epoch(&mut self) -> bool {
        if let Some(next) = self.context_epoch.checked_add(1) {
            self.context_epoch = next;
            false
        } else {
            self.invalidate_translations();
            self.context_epoch = 0;
            true
        }
    }
    // A recent identity is selected again: its id, with its use now.
    #[inline(always)]
    fn use_recent(&mut self, slot: usize) -> u64 {
        #[cfg(feature = "test-hooks")]
        diag::note_context(diag::ContextNote::Recent);
        let entry = self.recent.slots[slot].as_mut().unwrap();
        entry.epoch = self.context_epoch;
        entry.id
    }
    // The id of `stamp`, which no recent entry holds: retained, or created
    // (evicting the least recently used identity at the bound).
    fn enter_context(&mut self, stamp: LegacyContextStamp, quick: u64) -> u64 {
        if let Some(context) = self.contexts.get_mut(&stamp) {
            #[cfg(feature = "test-hooks")]
            diag::note_context(diag::ContextNote::Retained);
            context.last_used = self.context_epoch;
            let id = context.id;
            self.remember_recent(stamp, id, quick);
            return id;
        }
        if self.contexts.len() == MAX_RETAINED_CONTEXTS {
            // The LRU sees every recent use before choosing.
            for recent in std::mem::take(&mut self.recent.slots).into_iter().flatten() {
                self.contexts.get_mut(&recent.stamp).unwrap().last_used = recent.epoch;
            }
            let oldest = *self
                .contexts
                .iter()
                .min_by_key(|(_, context)| context.last_used)
                .unwrap()
                .0;
            let evicted = self.contexts.remove(&oldest).unwrap();
            // Identities are never reused before a translation flush
            // (`next_context_id`), so no key or link can name the
            // evicted one again: its Flat32 and Segmented proofs are
            // never returned, and the proof map's bound sweeps them
            // first as unused (xj-to9.56) instead of a walk over every
            // proof per eviction. Every creation also advances the
            // epoch, whose rollover flushes first, so the counter
            // never reaches Direct's `u64::MAX`. Paged links name the
            // paging state's independent identity; evicting this complete
            // stamp does not expire them. Checked blocks have no other bound.
            self.links.invalidate_unpaged();
            self.blocks.retain(|key, _| key.context_id != evicted.id);
            #[cfg(feature = "test-hooks")]
            diag::note_context(diag::ContextNote::Evicted {
                id: evicted.id,
                fields: oldest.diag_fields(),
            });
        }
        let id = self.next_context_id;
        self.next_context_id += 1;
        #[cfg(feature = "test-hooks")]
        diag::note_context(diag::ContextNote::Created {
            id,
            previous: self.stamp.map(|s| s.diag_fields()),
            fields: stamp.diag_fields(),
        });
        self.contexts.insert(
            stamp,
            RetainedContext {
                id,
                last_used: self.context_epoch,
            },
        );
        self.remember_recent(stamp, id, quick);
        id
    }
    // `sync_class` with a reduced identity found in `recent[slot]`: whether
    // it is done, as the full path would have done it. An epoch rollover
    // takes the full path, which flushes.
    #[inline(always)]
    fn resync_recent(&mut self, slot: usize, force: bool) -> bool {
        // Ids name one stamp each: the last identity, unless Direct.
        let same = self.context_id != u64::MAX
            && self.recent.slots[slot].as_ref().unwrap().id == self.context_id;
        if same && !force {
            return true;
        }
        let Some(next) = self.context_epoch.checked_add(1) else {
            return false;
        };
        #[cfg(feature = "test-hooks")]
        if !same {
            diag::note_context(diag::ContextNote::Switch);
        }
        self.context_epoch = next;
        self.context_id = self.use_recent(slot);
        if !same {
            self.stamp = Some(self.recent.slots[slot].as_ref().unwrap().stamp);
            self.recent.quick = 0;
        }
        true
    }
    // A full Checked block map drops a quarter of its blocks in map order:
    // each is fetched and compared with its bytes on every entry, so a
    // dropped one only lifts again.
    #[cold]
    #[inline(never)]
    fn drop_checked_blocks(&mut self) {
        let gone: Vec<LegacyBlockKey> = self
            .blocks
            .keys()
            .take(MAX_CHECKED_BLOCKS / 4)
            .copied()
            .collect();
        for key in gone {
            self.blocks.remove(&key);
        }
    }
    // `stamp` becomes recent in a free slot, or in place of the least
    // recently used entry, whose epoch returns to the LRU.
    fn remember_recent(&mut self, stamp: LegacyContextStamp, id: u64, quick: u64) {
        let slot = if let Some(free) = self.recent.slots.iter().position(Option::is_none) {
            free
        } else {
            let oldest = (0..RECENT_CONTEXTS)
                .min_by_key(|&i| self.recent.slots[i].as_ref().unwrap().epoch)
                .unwrap();
            let old = self.recent.slots[oldest].take().unwrap();
            self.contexts.get_mut(&old.stamp).unwrap().last_used = old.epoch;
            oldest
        };
        self.recent.slots[slot] = Some(RecentContext {
            stamp,
            id,
            epoch: self.context_epoch,
            quick,
            context: None,
        });
    }
    /// `sync_class(cpu, model, true, class)` when a recent identity whose
    /// context is kept is the live state's complete stamp: that context, the
    /// one `derive_legacy_context` returns for it, whose class is `class`
    /// (xj-to9.59). `None` leaves everything as it was.
    #[inline(always)]
    fn reselect_recent(&mut self, cpu: &CpuState, model: LegacyCpuModel) -> Option<MachineContext> {
        // A rollover takes `sync_class`, which flushes.
        if self.context_epoch == u64::MAX {
            return None;
        }
        let quick = LegacyContextStamp::quick(cpu);
        let slot = self.recent.slots.iter().position(|r| {
            r.as_ref().is_some_and(|r| {
                r.context.is_some() && r.quick == quick && r.stamp.is_identity_of(cpu, model)
            })
        })?;
        self.context_dirty();
        let current = self.context_id;
        let entry = self.recent.slots[slot].as_ref().unwrap();
        // Ids name one stamp each: the last identity, unless Direct.
        let same = current != u64::MAX && entry.id == current;
        let context = entry.context;
        #[cfg(feature = "test-hooks")]
        if !same {
            diag::note_context(diag::ContextNote::Switch);
        }
        self.context_epoch += 1;
        self.context_id = self.use_recent(slot);
        if !same {
            self.stamp = Some(self.recent.slots[slot].as_ref().unwrap().stamp);
            self.recent.quick = quick;
        }
        self.checked_reduced = false;
        self.recent.complete = Some((self.recent.selection, self.context_id));
        context
    }
    /// Keeps `context`, derived from the live state, with the identity
    /// `sync_class` just selected for it: complete stamps or paged live-segment
    /// identities, whose class is rederived before reusing this context.
    fn keep_context(&mut self, cpu: &CpuState, context: MachineContext) {
        let class = context.segment_class;
        if matches!(
            class,
            crate::SegmentClass::Direct | crate::SegmentClass::Flat32
        ) || LegacyContextStamp::reduced(cpu, class)
        {
            return;
        }
        let current = self.context_id;
        if let Some(entry) = self
            .recent
            .slots
            .iter_mut()
            .flatten()
            .find(|r| r.id == current)
        {
            entry.context = Some(context);
        }
    }
    fn resolve<const KIND: u8>(
        &mut self,
        vm: &Vm,
        cpu: &CpuState,
        model: LegacyCpuModel,
        context: MachineContext,
        _exit_word: &AtomicU64,
    ) -> Result<(Arc<IrBlock>, BlockWalk), Exit> {
        // xj-to9.103: a turn under an unpaged Checked identity, out of line.
        if self.checked_reduced {
            if let Some(found) = self.resolve_checked::<KIND>(vm, cpu, model, context, _exit_word) {
                return found;
            }
        }
        #[cfg(feature = "test-hooks")]
        diag::drain_contexts(&vm.live_fields.diag);
        if self.task_switch.context().is_some() {
            if let Some(retry) = &self.instruction_retry {
                return Ok((retry.ir.clone(), retry.walk));
            }
        }
        if matches!(
            context.segment_class,
            crate::SegmentClass::Flat32 | crate::SegmentClass::Segmented
        ) {
            return self.resolve_flat32(vm, cpu, model, context, _exit_word);
        }
        let linear_fetch = crate::legacy::access(
            cpu,
            context.generation,
            SegmentId::Cs,
            cpu.rip,
            1,
            crate::AccessKind::Execute,
        )? as u32;
        let key = CodeShape::new(context, cpu, model.model_semantics_id).private_key(
            self.owner_id,
            self.context_id,
            cpu.rip as u32,
            linear_fetch,
        );
        // Decision-16 §3: finish the already decoded instruction on a device
        // retry. A partial CALL frame can overwrite the CALL's own bytes;
        // its IR must survive eviction and reuse of the translation's context ID.
        if let Some(retry) = &self.instruction_retry {
            if retry.stamp == LegacyContextStamp::new(cpu, model)
                && retry.ip == cpu.rip
                && retry.mxcsr_mode == key.mxcsr_mode
            {
                return Ok((retry.ir.clone(), retry.walk));
            }
        }

        // One-instruction blocks bound fault visibility and SMC. Re-fetch each
        // dependent byte, even on cache hits: permissions, policy and physical
        // aliases are checked before executing that instruction, without page
        // version/TLB assumptions reserved for the paging phase.
        let bytes = fetch_watched(
            vm,
            cpu,
            context,
            cpu.rip,
            None,
            self.blocks.get(&key).map_or(&[][..], |block| &block.bytes),
        )?;
        if let Some(block) = self.blocks.get(&key) {
            if block.bytes == bytes {
                probe!(PROOFS);
                return Ok((block.ir.clone(), block.walk));
            }
            self.checked_rewrite = true;
        }
        probe!(LIFTS);
        #[cfg(feature = "test-hooks")]
        vm.live_fields.diag.segment_lift(&context);
        let ir = crate::lift::legacy::instruction_for_profile(
            &bytes,
            cpu.rip as u32,
            context,
            vm.machine_model_profile(context.generation),
            crate::lift::legacy::alignment_mask(cpu),
        )
        .map_err(|error| match error {
            crate::lift::LiftError::Unsupported { addr, bytes, len } => {
                Exit::unknown_instruction(addr, bytes, len)
            }
            crate::lift::LiftError::DecodeFault { addr } => {
                Exit::unmapped_memory(addr, crate::AccessKind::Execute)
            }
        })?;
        let ir = Arc::new(ir);
        let walk = if KIND >= MACHINE_DISPATCH {
            BlockWalk::for_ir::<true>(&ir)
        } else {
            BlockWalk::for_ir::<false>(&ir)
        };
        #[cfg(test)]
        {
            self.lifts += 1;
        }
        if self.blocks.len() >= MAX_CHECKED_BLOCKS {
            self.drop_checked_blocks();
        }
        self.blocks.insert(
            key,
            Block {
                ir: ir.clone(),
                walk,
                bytes,
            },
        );
        Ok((ir, walk))
    }
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn execute_protected_block<const ROUTED: bool, const ORDER: u8, const BOUND: bool>(
        &mut self,
        ir: &Arc<IrBlock>,
        cpu: &mut CpuState,
        memory: &crate::memory::Memory,
        scratch: &mut impl crate::interp::ScratchBuffer,
        model: LegacyCpuModel,
        retired: u64,
    ) -> crate::interp::legacy::Progress {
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
            let continuing = self.rep_flags.as_ref().is_some_and(|saved| {
                saved.same_instruction(ir) && saved.matches(cpu, model, retired)
            });
            if !continuing {
                self.rep_flags = Some(Box::new(RepFlags {
                    ir: Arc::clone(ir),
                    stamp: LegacyContextStamp::new(cpu, model),
                    cursor: RepFlags::cursor(cpu),
                    flags: cpu.flags,
                    system_flags: cpu.rflags_system,
                    origin: cpu.flags,
                    retired,
                }));
            }
        } else {
            self.rep_flags = None;
        }
        let progress = if ir
            .legacy_context
            .is_some_and(|c| c.regime == MachineRegime::Virtual8086)
        {
            crate::interp::legacy::virtual8086::execute_block::<ROUTED, ORDER>(
                ir,
                cpu,
                memory,
                scratch,
                &mut self.task_switch,
            )
        } else {
            crate::interp::legacy::execute_checked::<ROUTED, ORDER, BOUND>(
                ir,
                cpu,
                memory,
                scratch,
                &mut self.task_switch,
            )
        };
        if let Some(saved) = self.rep_flags.as_mut() {
            let fault = progress.outcome.as_ref().is_some_and(|outcome| {
                outcome.as_ref().is_err_and(|exit| {
                    matches!(exit, Exit::UnmappedMemory { .. })
                        || exit
                            .fault_metadata()
                            .is_some_and(|m| m.class() == crate::fault::FaultClass::Fault)
                })
            });
            if fault {
                cpu.flags = saved.origin;
                self.rep_flags = None;
            } else if progress.retired != 0 || cpu.rip != ir.guest_start {
                self.rep_flags = None;
            } else {
                saved.cursor = RepFlags::cursor(cpu);
                saved.flags = cpu.flags;
                saved.system_flags = cpu.rflags_system;
            }
        }
        progress
    }
}

/// The outcome of [`Vcpu::split_retry`].
enum SplitRetry {
    /// The rest of the block completed on its re-execution.
    Done { mode_change: bool },
    /// The exit to handle: the first attempt's, or the re-execution's.
    Exit(Exit),
}

impl Vcpu {
    /// A turn's drain of its code notices (xj-to9.106): whether a code drop
    /// is to be counted, the drain's own (`dispatched`) or one a
    /// publication drained before it (`Execution::drain_dropped`).
    #[cold]
    #[inline(never)]
    fn counted_drop(&mut self, dispatched: bool) -> bool {
        #[cfg(feature = "test-hooks")]
        self.churn_drained();
        let execution = self.legacy_execution.as_mut().unwrap();
        #[cfg(any(test, feature = "test-hooks"))]
        if dispatched {
            if let Some(census) = execution.machine_jit.smc_census() {
                census.drops_dispatched += 1;
            }
        }
        #[cfg(feature = "test-hooks")]
        if execution.drain_dropped {
            crate::churn::diagnostic("demotion", "drain-another-path");
        }
        std::mem::take(&mut execution.drain_dropped) || dispatched
    }
    /// An interpreted application block ended with the containment miss `exit`. If
    /// its operand lies in adjacent RAM/ROM regions, the rest of the block is
    /// re-executed (`interp::split_application`) with the accounting of an
    /// interpreted block; otherwise `exit` is returned unchanged.
    #[cold]
    #[inline(never)]
    fn split_retry<const ROUTED: bool, const STEPPED: bool, const STOP: bool, const BOUND: bool>(
        &mut self,
        vm: &Vm,
        ir: &IrBlock,
        exit: Exit,
        code_base: u64,
        exit_word: &AtomicU64,
        steps: &mut crate::interp::StepContext,
    ) -> SplitRetry {
        let mut info = crate::interp::RetireInfo {
            code_base,
            consistency: vm.consistency,
            sti_shadow: self.sti_shadow,
            ss_shadow: self.ss_shadow & SS_HOLD != 0,
            exit_request: Some(exit_word),
            trace: vm.lockstep_trace.as_deref(),
            ..Default::default()
        };
        let result = match crate::interp::split_application::<ROUTED, STEPPED, STOP, BOUND>(
            exit,
            ir,
            &mut self.cpu,
            &vm.mem,
            &mut self.interp_scratch,
            &mut info,
            steps,
        ) {
            Ok(result) => result,
            Err(exit) => return SplitRetry::Exit(exit),
        };
        self.retired += info.retired;
        self.executed += info.retired;
        self.sti_shadow = info.sti_shadow;
        self.ss_shadow = u8::from(info.ss_shadow);
        match result {
            crate::interp::BlockResult::Continue => SplitRetry::Done { mode_change: false },
            crate::interp::BlockResult::ModeChange => SplitRetry::Done { mode_change: true },
            crate::interp::BlockResult::Exit(exit) => SplitRetry::Exit(exit.into_exit()),
        }
    }

    #[cold]
    #[inline(never)]
    fn keep_alias_retry(slot: &mut Option<Box<Execution>>, cpu: &CpuState, ir: Arc<IrBlock>) {
        // Decision-16 §3: a frame's stores can replace its own instruction bytes.
        // Use the Machine continuation and retain only the unfinished instruction.
        let model = LegacyCpuModel {
            generation: CpuGeneration::I286,
            model_semantics_id: 0,
        };
        let execution = slot.get_or_insert_with(|| Box::new(Execution::new()));
        let ir = if ir.icount > 1 {
            execution.retry_slice(&ir, cpu.rip)
        } else {
            ir
        };
        execution.instruction_retry = Some(InstructionRetry {
            stamp: LegacyContextStamp::new(cpu, model),
            ip: cpu.rip,
            mxcsr_mode: cpu.mxcsr & crate::jit_abi::fp::MODE_MASK,
            ir,
            walk: BlockWalk::Shared,
        });
    }

    #[cold]
    fn alias_retry(&mut self) -> Option<Arc<IrBlock>> {
        let model = self.legacy_model.unwrap_or(LegacyCpuModel {
            generation: CpuGeneration::I286,
            model_semantics_id: 0,
        });
        let retry = self.legacy_execution.as_mut()?.instruction_retry.as_ref()?;
        if self.cpu.mmio_retry_active
            && self.cpu.owns_mmio_retry(self.cpu.rip)
            && retry.ip == self.cpu.rip
            && retry.stamp == LegacyContextStamp::new(&self.cpu, model)
            && retry.mxcsr_mode == self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK
        {
            return Some(retry.ir.clone());
        }
        self.clear_alias_retry();
        self.cpu.clear_mmio_parts();
        None
    }

    #[cold]
    pub(super) fn clear_alias_retry(&mut self) {
        if let Some(execution) = self.legacy_execution.as_mut() {
            execution.instruction_retry = None;
        }
    }

    #[cold]
    #[inline(never)]
    fn alias_mmio_exit(
        slot: &mut Option<Box<Execution>>,
        cpu: &CpuState,
        ir: Arc<IrBlock>,
        steps: u64,
        exit: crate::interp::InterpExit,
    ) -> DispatchResult {
        Self::keep_alias_retry(slot, cpu, ir);
        DispatchResult::Stepped(StepRun {
            steps,
            stop: StepStop::Exit(exit.into_exit()),
        })
    }

    /// The Real16 alias dispatcher's containment miss: [`Self::split_retry`], then
    /// the dispatcher's handling of the exit that results. `None` continues the
    /// dispatch loop; `Some` is the stop to return.
    #[cold]
    #[inline(never)]
    fn split_alias<const ROUTED: bool, const STEPPED: bool, const STOP: bool, const BOUND: bool>(
        &mut self,
        vm: &Vm,
        ir: &IrBlock,
        exit: Exit,
        exit_word: &AtomicU64,
        steps: &mut crate::interp::StepContext,
    ) -> Option<StepStop> {
        let code_base = u64::from(self.cpu.cs) << 4;
        let exit = match self
            .split_retry::<ROUTED, STEPPED, STOP, BOUND>(vm, ir, exit, code_base, exit_word, steps)
        {
            SplitRetry::Done { .. } => return None,
            SplitRetry::Exit(exit) => exit,
        };
        if matches!(exit, Exit::MmioRead { .. } | Exit::MmioWrite { .. }) {
            Self::keep_alias_retry(
                &mut self.legacy_execution,
                &self.cpu,
                retry_instruction(ir, self.cpu.rip),
            );
        }
        Some(StepStop::Exit(match exit {
            Exit::Syscall => self.syscall_interpreted(ir),
            Exit::Interrupted => {
                let path = if !STEPPED || steps.string_interrupted {
                    crate::FaultPath::Helper {
                        family: crate::FaultHelper::String,
                        caller: crate::HelperCaller::Interpreter,
                    }
                } else {
                    crate::FaultPath::Interpreter
                };
                self.interrupted(path, false)
            }
            Exit::Exception { addr, vector, .. } => {
                match crate::interp::deliver_interrupt(
                    &mut self.cpu,
                    &vm.mem,
                    addr,
                    vector,
                    addr,
                    vm.consistency,
                )
                .into_step()
                {
                    StepResult::Continue => {
                        self.sti_shadow = false;
                        self.ss_shadow = 0;
                        return None;
                    }
                    StepResult::Exit(exit) => exit,
                }
            }
            exit => exit,
        }))
    }

    /// The application dispatcher's containment miss: [`Self::split_retry`], then
    /// the dispatcher's qualification of the exit that results. `Ok` reports
    /// whether the completed block changed the MXCSR mode.
    #[cold]
    #[inline(never)]
    fn split_application<const ROUTED: bool, const BOUND: bool>(
        &mut self,
        vm: &Vm,
        ir: &IrBlock,
        exit: Exit,
        code_base: u64,
        exit_word: &AtomicU64,
    ) -> Result<bool, Exit> {
        match self.split_retry::<ROUTED, false, false, BOUND>(
            vm,
            ir,
            exit,
            code_base,
            exit_word,
            &mut crate::interp::StepContext::default(),
        ) {
            SplitRetry::Done { mode_change } => Ok(mode_change),
            SplitRetry::Exit(Exit::Syscall) => Err(self.syscall_interpreted(ir)),
            SplitRetry::Exit(Exit::Interrupted) => Err(self.interrupted(
                crate::FaultPath::Helper {
                    family: crate::FaultHelper::String,
                    caller: crate::HelperCaller::Interpreter,
                },
                false,
            )),
            SplitRetry::Exit(exit @ Exit::Exception { .. }) => {
                Err(crate::interp::qualify_lifted_exit(exit, ir))
            }
            SplitRetry::Exit(exit) => Err(exit),
        }
    }
}

/// Retained retry slices (`retry_instruction`): an instruction that hands off
/// a transfer again after its first completion (a read-modify-write's store,
/// a split operand's second piece, a declined in-block result) re-executes
/// from a one-instruction slice of its block. Building one per transfer
/// allocated and freed an `IrBlock` per handled store of such an instruction
/// (a PC-class embedder's game: 1.3 % of host time in the allocator's clock
/// read and 0.8 % in its free and allocate paths); a few sites alternate in
/// a frame loop, so a handful are kept, each with the source block it was cut
/// from, which keeps the source's address from being reused while it is a key.
/// The bound is `RETRY_SLICES` source blocks and their slices, held past their
/// proofs at most until replaced, a translation flush or an execution reset.
// Optimization row: retry slices.
#[derive(Default)]
pub(super) struct RetrySlices {
    entries: [Option<(Arc<IrBlock>, Arc<IrBlock>)>; RETRY_SLICES],
    next: usize,
}
const RETRY_SLICES: usize = 8;
impl RetrySlices {
    fn get(&mut self, ir: &Arc<IrBlock>, ip: u64) -> Arc<IrBlock> {
        for (source, slice) in self.entries.iter().flatten() {
            if Arc::ptr_eq(source, ir) && slice.guest_start == ip {
                return slice.clone();
            }
        }
        let slice = retry_instruction(ir, ip);
        self.entries[self.next] = Some((ir.clone(), slice.clone()));
        self.next = (self.next + 1) % RETRY_SLICES;
        slice
    }
    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }
}

fn retry_instruction(ir: &IrBlock, ip: u64) -> Arc<IrBlock> {
    let start = ir
        .ops
        .iter()
        .position(|op| matches!(op, IrOp::InsnStart { guest_addr } if *guest_addr == ip))
        .unwrap();
    let end = ir.ops[start + 1..]
        .iter()
        .position(|op| matches!(op, IrOp::InsnStart { .. }))
        .map_or(ir.ops.len(), |offset| start + 1 + offset);
    let next = match ir.ops.get(end) {
        Some(IrOp::InsnStart { guest_addr }) => *guest_addr,
        _ => ir.guest_start + u64::from(ir.guest_len),
    };
    let mut ops = ir.ops[start..end].to_vec();
    if matches!(
        ir.ops.last(),
        Some(IrOp::Legacy(crate::legacy::LegacyOp::SharedWalk))
    ) && !matches!(
        ops.last(),
        Some(IrOp::Legacy(crate::legacy::LegacyOp::SharedWalk))
    ) {
        ops.push(IrOp::Legacy(crate::legacy::LegacyOp::SharedWalk));
    }
    Arc::new(IrBlock {
        mode: ir.mode,
        guest_start: ip,
        guest_len: (next - ip) as u32,
        icount: 1,
        temp_count: ir.temp_count,
        ops,
        legacy_context: ir.legacy_context,
        link_exit: false,
    })
}

fn raw_direct(cpu: &CpuState) -> bool {
    cpu.legacy.a20_enabled != 0
        || [cpu.cs, cpu.ds, cpu.es, cpu.ss, cpu.fs, cpu.gs]
            .iter()
            .all(|selector| *selector <= 0xf000)
}

fn shared_instruction(insn: &iced_x86::Instruction) -> bool {
    use iced_x86::Mnemonic::*;
    // The compatibility decoder faults beyond ten bytes; I386 allows fifteen
    // (80286 PRM App. C item 10 p. C-2; 80386 PRM §14.7 item 6 p. 14-6).
    if insn.len() > 10 {
        return false;
    }
    // The alias wraps sequential IP; Machine retains EIP past FFFFh
    // (80386 PRM §14.7 item 8). Specialize this edge at lift time.
    if insn.ip() + insn.len() as u64 == 0x10000 {
        return false;
    }
    match insn.mnemonic() {
        Mov => !(0..insn.op_count()).any(|i| {
            insn.op_register(i).is_cr()
                || insn.op_register(i).is_dr()
                || insn.op_register(i).is_tr()
        }),
        Push | Pop | Call | Ret | Retf | Jmp | Pushf | Pushfd | Popf | Popfd | Pusha | Pushad
        | Popa | Popad | Iret | Iretd | Enter | Leave | Les | Lds | Lss | Lfs | Lgs | Bound
        | Xlatb | Loop | Loope | Loopne | Jcxz | Jecxz => true,
        Movsb | Movsw | Movsd | Stosb | Stosw | Stosd | Lodsb | Lodsw | Lodsd | Cmpsb | Cmpsw
        | Cmpsd | Scasb | Scasw | Scasd => {
            // The frozen alias has no FS/GS segment personality and uses #GP
            // for SS limits; Machine I386 has FS/GS and #SS (PRM §14.6 Table 14-1).
            insn.is_string_instruction()
                && !matches!(
                    insn.memory_segment(),
                    iced_x86::Register::FS | iced_x86::Register::GS | iced_x86::Register::SS
                )
        }
        Lea | Add | Adc | Sub | Sbb | And | Or | Xor | Cmp | Test | Inc | Dec | Neg | Not
        | Xchg | Shl | Sal | Shr | Sar | Rol | Ror | Rcl | Rcr | Shld | Shrd | Mul | Imul | Div
        | Idiv | Movzx | Movsx | Cbw | Cwde | Cwd | Cdq | Clc | Stc | Cmc | Cld | Std | Lahf
        | Sahf | Nop | Hlt | In | Out | Cli | Sti => true,
        Jb | Jbe | Je | Jg | Jge | Jl | Jle | Jae | Ja | Jne | Jno | Jnp | Jns | Jo | Jp | Js => {
            // The frozen alias's conditional-branch IP wrap is outside the
            // unified stack/control families; Machine checks the full EIP.
            insn.code().op_code().operand_size() != 32
        }
        _ => false,
    }
}

#[cfg(feature = "test-hooks")]
#[cold]
#[inline(never)]
fn drain_dispatcher(vm: &Vm, exit_word: &AtomicU64) {
    let _scope = crate::churn::Scope::enter("dispatcher-drain");
    vm.handle_smc(exit_word);
}

#[inline(always)]
fn resolve_direct(
    vm: &Vm,
    vcpu: &mut Vcpu,
    context: MachineContext,
    exit_word: &AtomicU64,
    physical: u64,
) -> Result<(Arc<IrBlock>, BlockWalk), Exit> {
    let cpu = &vcpu.cpu;
    let proofs = &mut vcpu.legacy_execution.as_mut().unwrap().direct_proofs;
    let key = CodeShape::live(context, cpu, vcpu.legacy_model).direct_key(physical);
    if let Some(CachedBlock::Interpreted(ir)) = vm.cache.get_for_dispatch(key, vm.time_enabled) {
        #[cfg(debug_assertions)]
        vm.mem
            .sample_code_covered(physical, physical + u64::from(ir.guest_len));
        if ir.guest_start == cpu.rip {
            if let Some(walk) = proofs.get(&ir, cpu.rip) {
                return Ok((ir, walk));
            }
            if ir.legacy_context == Some(context) {
                if !vm.machine_compile_requested
                    || !compiled::captures(vm)
                    || !vm.cache.machine_capture_wanted(physical)
                {
                    let walk = proofs.insert(&ir, cpu.rip);
                    return Ok((ir, walk));
                }
                return resolve_direct_image(vm, vcpu, context, exit_word, physical, key, ir);
            }
        }
    }
    resolve_direct_miss(vm, vcpu, context, exit_word, physical, key)
}

#[cold]
#[inline(never)]
fn resolve_direct_image(
    vm: &Vm,
    vcpu: &mut Vcpu,
    context: MachineContext,
    exit_word: &AtomicU64,
    physical: u64,
    key: BlockKey,
    ir: Arc<IrBlock>,
) -> Result<(Arc<IrBlock>, BlockWalk), Exit> {
    let cpu = &vcpu.cpu;
    let model = compiled::machine_model_id(vcpu.legacy_model, context.generation);
    let image = vm.cache.shared_machine_image(key, &ir);
    if !compiled::capture_admitted(cpu, context, &ir)
        || image.as_ref().is_some_and(|image| {
            image.key == compiled::machine_key(&ir, physical, context, cpu, model)
        })
    {
        let walk = vcpu
            .legacy_execution
            .as_mut()
            .unwrap()
            .direct_proofs
            .insert(&ir, cpu.rip);
        return Ok((ir, walk));
    }
    resolve_direct_miss(vm, vcpu, context, exit_word, physical, key)
}

#[cold]
#[inline(never)]
fn resolve_direct_miss(
    vm: &Vm,
    vcpu: &mut Vcpu,
    context: MachineContext,
    exit_word: &AtomicU64,
    physical: u64,
    key: BlockKey,
) -> Result<(Arc<IrBlock>, BlockWalk), Exit> {
    let capturing = compiled::capture_context(
        vm.machine_compile_requested && compiled::captures(vm),
        context,
    ) && vm.cache.machine_capture_wanted(physical);
    // The executing vCPU's selected identity is read only on this cold path.
    let model = compiled::machine_model_id(vcpu.legacy_model, context.generation);
    let (ir, _image) = if capturing {
        resolve_direct_uncached::<true>(vm, &vcpu.cpu, context, model, exit_word, physical, key)?
    } else {
        resolve_direct_uncached::<false>(vm, &vcpu.cpu, context, model, exit_word, physical, key)?
    };
    let walk = vcpu
        .legacy_execution
        .as_mut()
        .unwrap()
        .direct_proofs
        .insert(&ir, vcpu.cpu.rip);
    Ok((ir, walk))
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn resolve_direct_uncached<const CAPTURE: bool>(
    vm: &Vm,
    cpu: &CpuState,
    context: MachineContext,
    model: compiled::MachineModelId,
    exit_word: &AtomicU64,
    physical: u64,
    key: BlockKey,
) -> Result<LiftedDirect, Exit> {
    if cpu.rip > 0xffff {
        // 80386 PRM §14.7 item 8: EIP outside CS faults before fetching.
        crate::legacy::access(
            cpu,
            context.generation,
            SegmentId::Cs,
            cpu.rip,
            1,
            crate::AccessKind::Execute,
        )?;
    }
    loop {
        let source = crate::memory::LiftSource::new(&vm.mem);
        let generation = vm.cache.publication_generation();
        let proof_generation = if CAPTURE {
            vm.cache.proof_generation()
        } else {
            crate::vm::invalidation::SourceGeneration::ZERO
        };
        let mut snapshot = Vec::new();
        let permit = vm.mem.fetch_permit();
        let mut failure = None;
        let lifted = crate::lift::lift_block_context(
            &vm.mem,
            FetchAddr {
                pa: physical,
                ip: cpu.rip,
            },
            CpuMode::Real16,
            &mut failure,
            &source,
            Some(context),
        );
        let mut ir = if let Ok(mut ir) = lifted {
            let mut code = vec![0; ir.guest_len as usize];
            let copied = vm.mem.fetch_code(physical, &mut code).unwrap_or(0);
            code.truncate(copied);
            let mut decoder = Decoder::with_ip(
                16,
                &code,
                cpu.rip,
                crate::model::decode::SYSTEM_DECODER_OPTIONS,
            );
            let mut count = 0;
            let mut end = cpu.rip;
            let mut special = None;
            let mut flag_shared = None;
            let mut strings = Vec::new();
            let mut scratch = Vec::new();
            while decoder.can_decode() {
                let position = decoder.position();
                let insn = decoder.decode();
                let bytes = &code[position..decoder.position()];
                // Match incremental Machine fetch: an unavailable I286 opcode
                // byte wins before a later ESC can reach its MSW gate.
                let profile = vm.machine_model_profile(context.generation);
                let isa = profile.isa;
                // The catalogue's length limit (xj-50w.13; I286 PRM App. C
                // item 10 p. C-2): a fetch holds at most that many bytes, so
                // the reference sees what the Checked fetch sees, also when an
                // unavailable opcode lies past the limit.
                let bytes = &bytes[..bytes
                    .len()
                    .min(profile.max_insn_len.map_or(15, usize::from))];
                let reference_bytes = if isa.legacy_segments_only() && isa.unavailable_prefix(bytes)
                {
                    let end = (1..=bytes.len())
                        .find(|&end| isa.unavailable_prefix(&bytes[..end]))
                        .expect("unavailable opcode byte");
                    &bytes[..end]
                } else {
                    bytes
                };
                let reference = crate::lift::legacy::instruction_into(
                    reference_bytes,
                    insn.ip() as u32,
                    context,
                    profile,
                    crate::lift::legacy::alignment_mask(cpu),
                    (context.generation == CpuGeneration::I386
                        && !insn.is_invalid()
                        && reference_bytes.len() == insn.len())
                    .then_some(&insn),
                    std::mem::take(&mut scratch),
                );
                // Decisions 39/40: flags and SS loads report a boundary
                // for this instruction alone; preserve interpreter-only shapes.
                if compiled::capture_context(vm.machine_compile_requested, context)
                    && (matches!(
                        insn.mnemonic(),
                        iced_x86::Mnemonic::Pushf
                            | iced_x86::Mnemonic::Pushfd
                            | iced_x86::Mnemonic::Popf
                            | iced_x86::Mnemonic::Popfd
                            | iced_x86::Mnemonic::Cli
                            | iced_x86::Mnemonic::Sti
                    ) || reference.as_ref().is_ok_and(|r| {
                        r.ops.iter().any(|op| {
                            matches!(
                                op,
                                IrOp::Legacy(crate::legacy::LegacyOp::LoadSegment {
                                    segment: crate::SegmentId::Ss,
                                    ..
                                })
                            )
                        })
                    }))
                {
                    // A shorter prefix must keep its original walk: removing
                    // an opaque flag op must not select the Shared walk.
                    let shared = !ir.ops.iter().any(|op| {
                        matches!(op, IrOp::Legacy(op) if crate::lift::legacy::shared_helper(op))
                    });
                    flag_shared = Some(shared);
                    special = reference.ok().map(|mut instruction| {
                        if shared {
                            instruction
                                .ops
                                .push(IrOp::Legacy(crate::legacy::LegacyOp::SharedWalk));
                        }
                        instruction
                    });
                    break;
                }
                let allowed = !insn.is_invalid()
                    && shared_instruction(&insn)
                    && reference.as_ref().is_ok_and(|r| {
                        !r.ops.iter().any(|op| {
                            matches!(
                                op,
                                IrOp::Trap { .. }
                                    | IrOp::Legacy(crate::legacy::LegacyOp::Refuse { .. })
                            )
                        })
                    });
                if !allowed {
                    special = if insn.is_invalid() {
                        None
                    } else {
                        reference.ok()
                    };
                    break;
                }
                if let Some(op) = reference.as_ref().ok().and_then(|ir| {
                    ir.ops.iter().find(|op| {
                        matches!(op, IrOp::Legacy(crate::legacy::LegacyOp::String { .. }))
                    })
                }) {
                    strings.push((insn.ip(), op.clone()));
                }
                if let Ok(instruction) = reference {
                    scratch = instruction.ops;
                    scratch.clear();
                }
                count += 1;
                end = insn.ip() + insn.len() as u64;
            }
            if CAPTURE {
                snapshot = code;
            }
            if count == 0 {
                if let Some(ir) = special {
                    ir
                } else {
                    let bytes = fetch_watched(vm, cpu, context, cpu.rip, Some(&source), &[])?;
                    let instruction = crate::lift::legacy::instruction_for_profile(
                        &bytes,
                        cpu.rip as u32,
                        context,
                        vm.machine_model_profile(context.generation),
                        crate::lift::legacy::alignment_mask(cpu),
                    )
                    .map_err(|error| direct_refusal(cpu, error))?;
                    if CAPTURE {
                        snapshot = bytes;
                    }
                    instruction
                }
            } else {
                if end < ir.guest_start + u64::from(ir.guest_len) {
                    let stop = ir
                        .ops
                        .iter()
                        .position(
                            |op| matches!(op, IrOp::InsnStart { guest_addr } if *guest_addr == end),
                        )
                        .unwrap();
                    ir.ops.truncate(stop);
                }
                ir.guest_len = (end - cpu.rip) as u32;
                ir.icount = count;
                if !strings.is_empty() {
                    // Preserve the width-aware Machine string op. The generic
                    // walk uses its selector bases with the shared string engine;
                    // the frozen alias keeps its existing string IR.
                    let mut ops = Vec::with_capacity(ir.ops.len());
                    let mut string = false;
                    for op in ir.ops {
                        if let IrOp::InsnStart { guest_addr } = op {
                            ops.push(op);
                            string = false;
                            if let Some((_, body)) =
                                strings.iter().find(|(ip, _)| *ip == guest_addr)
                            {
                                ops.push(body.clone());
                                string = true;
                            }
                        } else if !string {
                            ops.push(op);
                        }
                    }
                    ir.ops = ops;
                }
                // Opaque instructions retain the instruction helper walk's fault
                // evidence and context handoff until the walks are unified.
                if flag_shared.unwrap_or_else(|| {
                    !ir.ops.iter().any(|op| {
                        matches!(op,
                    IrOp::Legacy(op) if crate::lift::legacy::shared_helper(op))
                    })
                }) {
                    ir.ops
                        .push(IrOp::Legacy(crate::legacy::LegacyOp::SharedWalk));
                }
                ir
            }
        } else {
            let bytes = fetch_watched(vm, cpu, context, cpu.rip, Some(&source), &[])?;
            let instruction = crate::lift::legacy::instruction_for_profile(
                &bytes,
                cpu.rip as u32,
                context,
                vm.machine_model_profile(context.generation),
                crate::lift::legacy::alignment_mask(cpu),
            )
            .map_err(|error| direct_refusal(cpu, error))?;
            if CAPTURE {
                snapshot = bytes;
            }
            instruction
        };
        ir.legacy_context = Some(context);
        if !source.validate() || permit.as_ref().is_some_and(|p| !p.is_current()) {
            continue;
        }
        if !source.publishable() {
            let CachedBlock::Interpreted(ir) = source.uncached(ir) else {
                unreachable!()
            };
            return Ok((ir, None));
        }
        let link_exit = links::link_exit(&ir);
        let ir = Arc::new(IrBlock { link_exit, ..ir });
        #[cfg(test)]
        vm.after_source_read();
        vm.handle_smc(exit_word);
        snapshot.truncate(ir.guest_len as usize);
        let image = if CAPTURE {
            compiled::capture_lift(
                vm,
                cpu,
                context,
                model,
                &ir,
                physical,
                proof_generation,
                snapshot,
            )
        } else {
            None
        };
        let on_mark = |spans: &[(u64, u32)]| {
            if vm.cache.publication_generation() != generation
                || permit.as_ref().is_some_and(|p| !p.is_current())
            {
                return false;
            }
            for (start, len) in spans {
                vm.mem.mark_code_sources(*start, *len);
            }
            true
        };
        let published = if let Some(image) = &image {
            vm.cache.insert_checked_image(
                key,
                &ir,
                vec![(physical, ir.guest_len)],
                image.clone(),
                on_mark,
            )
        } else {
            vm.cache.insert_checked(
                key,
                CachedBlock::Interpreted(ir.clone()),
                vec![(physical, ir.guest_len)],
                on_mark,
            )
        };
        if published {
            return Ok((ir, image));
        }
    }
}

// A Direct lift refusal reports the refused instruction's bytes, as the
// Checked resolver does (`resolve`) and the twenty-bit path does.
#[cold]
fn direct_refusal(cpu: &CpuState, error: crate::lift::LiftError) -> Exit {
    match error {
        crate::lift::LiftError::Unsupported { addr, bytes, len } => {
            Exit::unknown_instruction(addr, bytes, len)
        }
        crate::lift::LiftError::DecodeFault { .. } => {
            Exit::unknown_instruction(cpu.rip, [0; 15], 0)
        }
    }
}

std::thread_local! {
    static LIFT_SCRATCH: std::cell::RefCell<Vec<IrOp>> = const { std::cell::RefCell::new(Vec::new()) };
}

// Out of line, with the lift it calls: a resolver that inlines them gives its
// proof hits their stack frame.
#[inline(never)]
fn with_lift_scratch<T>(lift: impl FnOnce(&mut Vec<IrOp>) -> T) -> T {
    // Fetch policy callbacks may reenter a different vCPU on this thread.
    // Keep no TLS borrow across the lift or its callbacks.
    let mut scratch = LIFT_SCRATCH.with(|pool| std::mem::take(&mut *pool.borrow_mut()));
    let result = lift(&mut scratch);
    debug_assert!(scratch.is_empty());
    LIFT_SCRATCH.with(|pool| {
        let mut pool = pool.borrow_mut();
        if scratch.capacity() > pool.capacity() {
            *pool = scratch;
        }
    });
    result
}

struct InstructionBytes {
    bytes: [u8; 15],
    len: usize,
}

impl InstructionBytes {
    fn new(code: &[u8]) -> Self {
        let mut bytes = [0; 15];
        bytes[..code.len()].copy_from_slice(code);
        Self {
            bytes,
            len: code.len(),
        }
    }
}

impl std::ops::Deref for InstructionBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

// Copy only within the already selected code page, segment and RAM region.
// A partial or invalid decode retains incremental fetch and its fault order.
fn fetch_snapshot(
    vm: &Vm,
    cpu: &CpuState,
    context: MachineContext,
    ip: u64,
    bus: u64,
    source: &crate::memory::LiftSource<'_>,
) -> Option<(InstructionBytes, iced_x86::Instruction)> {
    #[cfg(test)]
    if vm.live_fields.incremental_fetch.load(Ordering::Relaxed) {
        return None;
    }
    if context.generation != CpuGeneration::I386 || vm.mem.fetch_policy.is_some() {
        return None;
    }
    let remaining = (u64::from(cpu.legacy.segments[0].limit) + 1).checked_sub(ip)?;
    let limit = remaining.min(15).min(4096 - (bus & 4095)) as usize;
    let limit = vm.mem.fetch_chunk_len(bus, limit).ok()?;
    if limit == 0 {
        return None;
    }
    source.watch(bus, limit);
    let mut bytes = [0; 15];
    let copied = vm.mem.fetch_code(bus, &mut bytes[..limit]).ok()?;
    let mut decoder = Decoder::with_ip(
        u32::from(context.default_operand_bits),
        &bytes[..copied],
        ip,
        crate::model::decode::SYSTEM_DECODER_OPTIONS,
    );
    let insn = decoder.decode();
    if insn.is_invalid() {
        return None;
    }
    let bytes = InstructionBytes {
        bytes,
        len: insn.len(),
    };
    source.record(bus, &bytes);
    #[cfg(test)]
    vm.live_fields.snapshots.fetch_add(1, Ordering::Relaxed);
    Some((bytes, insn))
}

/// Fetch the instruction at CS:IP. `expected` is the byte string this fetch
/// returned before for the same decode inputs (IP, operand size, model), or
/// empty: while the bytes read agree with it, its length is the stopping
/// point, and the per-byte decode that finds the end is not repeated.
fn fetch_watched(
    vm: &Vm,
    cpu: &CpuState,
    context: MachineContext,
    ip: u64,
    source: Option<&crate::memory::LiftSource<'_>>,
    expected: &[u8],
) -> Result<Vec<u8>, Exit> {
    // The catalogue's instruction-length limit (ten bytes on the 80286,
    // I286 PRM Appendix B #GP p. B-9; fifteen on the 80386) and formed-address
    // mask (`legacy::physical_mask`), resolved at compile time per model so
    // the per-byte loop carries no model data. A model with no limit (the
    // 8086 family) reads at most fifteen bytes, the decoder's maximum.
    const fn limit(model: crate::CpuModel) -> u64 {
        match model.profile().max_insn_len {
            Some(limit) => limit as u64,
            None => 15,
        }
    }
    use crate::legacy::{bus_model, physical_mask};
    match context.generation {
        CpuGeneration::I8086 => fetch_bytes::<
            { physical_mask(CpuGeneration::I8086) },
            { limit(bus_model(CpuGeneration::I8086)) },
        >(vm, cpu, context, ip, source, expected),
        CpuGeneration::I286 => fetch_bytes::<
            { physical_mask(CpuGeneration::I286) },
            { limit(bus_model(CpuGeneration::I286)) },
        >(vm, cpu, context, ip, source, expected),
        CpuGeneration::I386 => fetch_bytes::<
            { physical_mask(CpuGeneration::I386) },
            { limit(bus_model(CpuGeneration::I386)) },
        >(vm, cpu, context, ip, source, expected),
    }
}

fn fetch_bytes<const MASK: u32, const LIMIT: u64>(
    vm: &Vm,
    cpu: &CpuState,
    context: MachineContext,
    ip: u64,
    source: Option<&crate::memory::LiftSource<'_>>,
    expected: &[u8],
) -> Result<Vec<u8>, Exit> {
    let mut bytes = Vec::with_capacity(15);
    let mut agrees = !expected.is_empty();
    for i in 0..LIMIT {
        let linear = crate::legacy::access(
            cpu,
            context.generation,
            SegmentId::Cs,
            ip + i,
            1,
            crate::AccessKind::Execute,
        )?;
        let (addr, _) = crate::legacy::physical_span(cpu, MASK, linear, 1);
        if let Some(policy) = &vm.mem.fetch_policy {
            let verdict = policy.check(addr, &vm.mem);
            if verdict != crate::FetchVerdict::Allow {
                return Err(crate::fault::qualify_legacy_bus(
                    crate::fault::fetch_exit(
                        &vm.mem,
                        FetchAddr { pa: addr, ip },
                        CpuMode::Compat32,
                        addr,
                        Some(crate::lift::FetchFailure::Policy(verdict)),
                    ),
                    linear,
                    addr,
                ));
            }
        }
        if let Some(source) = source {
            source.watch(addr, 1);
        }
        let mut byte = [0];
        if let Err(trap) = vm.mem.fetch_code(addr, &mut byte) {
            return Err(crate::fault::qualify_legacy_bus(
                crate::fault::fetch_exit(
                    &vm.mem,
                    FetchAddr { pa: addr, ip },
                    CpuMode::Compat32,
                    addr,
                    Some(crate::lift::FetchFailure::Memory(trap)),
                ),
                linear,
                addr,
            ));
        }
        if let Some(source) = source {
            source.record(addr, &byte);
        }
        bytes.push(byte[0]);
        // The stopping rule below reads only these bytes and the decode
        // inputs, so the bytes that stopped it at `expected.len()` stop it
        // there again and continue it at every shorter length.
        agrees &= expected.get(bytes.len() - 1) == Some(&byte[0]);
        if agrees {
            if bytes.len() == expected.len() {
                break;
            }
            continue;
        }
        if crate::model::decode::unavailable_prefix_for_generation(context.generation, &bytes) {
            break;
        }
        let mut decoder = Decoder::with_ip(
            u32::from(context.default_operand_bits),
            &bytes,
            ip,
            crate::model::decode::SYSTEM_DECODER_OPTIONS,
        );
        let insn = decoder.decode();
        if !insn.is_invalid() {
            break;
        }
        if decoder.last_error() != DecoderError::NoMoreBytes
            && !locked_form_continues(&bytes, context, ip)
        {
            break;
        }
    }
    Ok(bytes)
}

// A LOCK form the 80286 executes (80286 PRM App. C item 11 p. C-2) is
// rejected by the strict decoder; keep fetching while it is still incomplete.
#[cold]
#[inline(never)]
fn locked_form_continues(bytes: &[u8], context: MachineContext, ip: u64) -> bool {
    if !crate::legacy::bus_model(context.generation)
        .profile()
        .quirks
        .lock_data_movement
        || !bytes
            .iter()
            .take_while(|b| matches!(b, 0x26 | 0x2e | 0x36 | 0x3e | 0xf0 | 0xf2 | 0xf3))
            .any(|b| *b == 0xf0)
    {
        return false;
    }
    let mut decoder = Decoder::with_ip(
        u32::from(context.default_operand_bits),
        bytes,
        ip,
        crate::model::decode::SYSTEM_DECODER_OPTIONS | iced_x86::DecoderOptions::NO_INVALID_CHECK,
    );
    decoder.decode().is_invalid() && decoder.last_error() == DecoderError::NoMoreBytes
}

#[inline(always)]
fn resolve_alias<const STEPPED: bool>(
    vm: &Vm,
    stats: &mut crate::time_stats::DispatchCounts,
    exit_word: &AtomicU64,
    sections: &AtomicU64,
    at: FetchAddr,
    mxcsr: u32,
) -> Result<Arc<IrBlock>, Exit> {
    stats.fetch_calls = stats.fetch_calls.saturating_add(1);
    let _time_fetch = vm
        .time_enabled
        .then(|| crate::time_stats::ResolveTimer::enter(stats.fetch_calls));
    let default = STEPPED || mxcsr & crate::jit_abi::fp::MODE_MASK == 0;
    let key = if default {
        BlockKey::new(at.pa, CpuMode::Real16)
    } else {
        BlockKey::with_mxcsr(at.pa, CpuMode::Real16, mxcsr)
    };
    loop {
        stats.lookups = stats.lookups.saturating_add(1);
        if let Some(CachedBlock::Interpreted(ir)) = vm.cache.get_for_dispatch(key, vm.time_enabled)
        {
            return Ok(ir);
        }
        stats.misses = stats.misses.saturating_add(1);
        if vm.time_enabled {
            crate::time_stats::ResolveTimer::miss();
        }
        let result = if default {
            resolve_alias_uncached::<true>(vm, exit_word, sections, at, mxcsr)
        } else {
            resolve_alias_uncached::<false>(vm, exit_word, sections, at, mxcsr)
        };
        match result {
            Ok(ir) => return Ok(ir),
            Err(ResolveFailure::Exit(exit)) => return Err(exit),
            Err(ResolveFailure::Retry) => {}
        }
    }
}
#[cold]
#[inline(never)]
fn resolve_alias_uncached<const DEFAULT: bool>(
    vm: &Vm,
    exit_word: &AtomicU64,
    sections: &AtomicU64,
    at: FetchAddr,
    mxcsr: u32,
) -> Result<Arc<IrBlock>, ResolveFailure> {
    let source = crate::memory::LiftSource::new(&vm.mem);
    resolve_interpreted_uncached::<DEFAULT>(
        vm,
        &source,
        exit_word,
        sections,
        at,
        CpuMode::Real16,
        mxcsr,
    )
    .map(|block| match block {
        CachedBlock::Interpreted(ir) => ir,
        _ => unreachable!(),
    })
}

impl Vcpu {
    // Twenty-bit run entry (xj-50w.15): a REP owner/restart pair is pending.
    #[inline(always)]
    pub(super) fn rep_restart20_pending(&self) -> bool {
        self.legacy_execution
            .as_deref()
            .is_some_and(|execution| execution.rep_restart20.is_some())
    }

    // Twenty-bit run entry (xj-50w.15): drop the pending REP owner/restart pair
    // when the host changed the string's bytes at CS:owner or one of its inputs
    // since the last run returned. The translation cache is not consulted, so
    // an eviction keeps the pair.
    #[cold]
    #[inline(never)]
    pub(super) fn forget_edited_rep_restart20(&mut self, vm: &Vm) {
        let execution = self.legacy_execution.as_mut().unwrap();
        let Some((cs, owner, _)) = execution.rep_restart20 else {
            return;
        };
        if execution.rep_inputs20.edited(vm, &self.cpu, cs, owner) {
            execution.rep_restart20 = None;
        }
    }

    // Twenty-bit run exit (xj-50w.15): a REP owner/restart pair is pending;
    // record its string for the next run's entry. Called before the run's
    // dispatch counts are published, while the VM is still in use.
    #[cold]
    #[inline(never)]
    pub(super) fn record_rep_restart20(&mut self, vm: &Vm) {
        let execution = self.legacy_execution.as_mut().unwrap();
        if let Some(pair) = execution.rep_restart20 {
            if !execution
                .rep_inputs20
                .record(vm, &self.cpu, &self.exit_request.word, pair)
            {
                execution.rep_restart20 = None;
            }
        }
    }

    #[inline(always)]
    pub(super) fn finish_comparison_attempt(&mut self, result: &Result<StepRun, StepRunError>) {
        if self.legacy_execution.as_ref().unwrap().rep_flags.is_some() {
            self.finish_owned_comparison_attempt(result);
        }
    }

    #[cold]
    #[inline(never)]
    fn finish_owned_comparison_attempt(&mut self, result: &Result<StepRun, StepRunError>) {
        let saved = self
            .legacy_execution
            .as_mut()
            .unwrap()
            .rep_flags
            .take()
            .unwrap();
        let continuing = match result {
            Ok(StepRun {
                stop: StepStop::IrqReady,
                ..
            }) => true,
            Ok(StepRun {
                stop: StepStop::Exit(exit),
                ..
            }) => match exit {
                Exit::BudgetExhausted
                | Exit::Interrupted
                | Exit::Device(crate::DeviceStop::IntrReady)
                | Exit::Device(crate::DeviceStop::Deadline { .. }) => true,
                Exit::MmioRead { .. }
                | Exit::MmioWrite { .. }
                | Exit::Device(crate::DeviceStop::Fault { .. }) => {
                    self.cpu.mmio_retry_active && self.cpu.owns_mmio_retry(self.cpu.rip)
                }
                _ => false,
            },
            Err(_) => false,
        };
        // Consume by default: faults, entry errors and future exit kinds cannot
        // retain an abandoned attempt through a reusable translation context.
        if continuing && saved.matches(&self.cpu, self.legacy_model.unwrap(), self.retired) {
            self.legacy_execution.as_mut().unwrap().rep_flags = Some(saved);
        }
    }

    #[cold]
    #[inline(never)]
    fn validate_legacy_debug_state(&self) -> Result<(), Exit> {
        // 80386 PRM §12.2.2 p. 12-4: L0–L3/G0–G3 enable breakpoints;
        // SDM Vol 3B §20.2.4 p. 20-5: GD enables debug-register traps.
        // Apply the MOV DR7 refusal policy to embedder-restored images too.
        if self.legacy_model.unwrap().generation == CpuGeneration::I386
            && self.cpu.debug_test_registers[crate::legacy::DebugTestRegister::Dr7 as usize]
                & 0x20ff
                != 0
        {
            return Err(self.unsupported_legacy(UnsupportedSystemOperation::LegacyDebugBreakpoints));
        }
        Ok(())
    }

    /// Compatibility alias for transfer witnesses; uses normal Machine entry.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn run_virtual8086_steps_for_test(
        &mut self,
        vm: &Vm,
        max_steps: u64,
        options: StepOptions,
    ) -> Result<StepRun, StepRunError> {
        self.run_steps(vm, max_steps, options)
    }

    /// Hand an outward exception back to the internal V86 delivery seam.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn deliver_virtual8086_fault_for_test(&mut self, vm: &Vm, exit: &Exit) -> Result<(), Exit> {
        let context = crate::legacy::derive_virtual8086_context_for_test(
            self.legacy_model.unwrap(),
            &self.cpu,
        )
        .map_err(|e| {
            self.unsupported_legacy(UnsupportedSystemOperation::InvalidLegacyContext(e))
        })?;
        let source = exception_source(exit).expect("exception witness");
        let ip = exit
            .fault_metadata()
            .map_or(self.cpu.rip, |m| m.saved_rip()) as u32;
        self.deliver_legacy_event::<false, 0>(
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

    pub(super) fn legacy_context_for_run(&self) -> Result<MachineContext, Exit> {
        self.validate_legacy_debug_state()?;
        let model = self.legacy_model.expect("legacy model");
        if self.twenty_bit_model() {
            return Ok(crate::lift::i8086::CONTEXT);
        }
        if let Some(context) = self
            .legacy_execution
            .as_ref()
            .and_then(|e| e.task_switch.context_for(&self.cpu))
        {
            return Ok(context);
        }
        if self.cpu.task_debug_trap != 0 {
            return Err(self.unsupported_legacy(UnsupportedSystemOperation::LegacyTaskDebugTrap));
        }
        let context = derive_legacy_context(model, &self.cpu).map_err(|e| {
            Exit::UnsupportedSystemContext {
                addr: self.cpu.rip,
                operation: UnsupportedSystemOperation::InvalidLegacyContext(e),
            }
        })?;
        // I286 PRM §10.4 p. 10-6; 80386 PRM §10.2.3 p. 10-3:
        // reset may fetch through the retained high CS base.
        // System-free models have already returned their permanent context.
        if !matches!(model.generation, CpuGeneration::I286 | CpuGeneration::I386)
            || self.cpu.rip > u64::from(u32::MAX)
        {
            return Err(self.unsupported_legacy(UnsupportedSystemOperation::LegacyEntryFacility));
        }
        Ok(context)
    }

    /// `legacy_context_for_run`, then a forced `sync_class` of its class:
    /// the dispatcher's reselection after a walk changed the context with
    /// paging on. A recent complete identity that is the live state's keeps
    /// the context derived for it, which is not derived again (xj-to9.59).
    /// Live-segment selections rederive their class before reusing that context.
    #[inline(never)]
    fn reselect_paged_context(&mut self) -> Result<MachineContext, Exit> {
        let model = self.legacy_model.expect("legacy model");
        let paged = !self.twenty_bit_model() && self.cpu.legacy.cr0 & (1 << 31) != 0;
        let execution = self.legacy_execution.as_mut().unwrap();
        // `legacy_context_for_run`'s other answers and refusals, in its order.
        if paged
            && execution.task_switch.context().is_none()
            && self.cpu.task_debug_trap == 0
            && self.cpu.rip <= u64::from(u32::MAX)
            && matches!(model.generation, CpuGeneration::I286 | CpuGeneration::I386)
            && !(model.generation == CpuGeneration::I386
                && self.cpu.debug_test_registers[crate::legacy::DebugTestRegister::Dr7 as usize]
                    & 0x20ff
                    != 0)
        {
            let state = paging::paging_state(&mut execution.paging);
            if !state.tlb.get_mut().segments.valid() {
                state.tlb.get_mut().segments.refresh(&self.cpu);
            }
            debug_assert!(state.tlb.get_mut().segments.describes(&self.cpu));
            let bits = state.tlb.get_mut().segments.bits();
            let class = if bits == execution.recent.paged_bits {
                execution
                    .recent
                    .paged_current
                    .and_then(|slot| {
                        execution.recent.slots[slot]
                            .as_ref()
                            .and_then(|r| r.context)
                    })
                    .map(|c| c.segment_class)
            } else {
                None
            };
            if let Some(class) = class {
                if let Some(context) = execution.retain_paged_selection(&self.cpu, model, class) {
                    debug_assert_eq!(derive_legacy_context(model, &self.cpu), Ok(context));
                    return Ok(context);
                }
                if let Some(context) = execution.reselect_paged_recent(&self.cpu, model, class) {
                    return Ok(context);
                }
                if execution.live_selection(&self.cpu, class) {
                    let context = execution
                        .recent
                        .paged_current
                        .and_then(|slot| {
                            execution.recent.slots[slot]
                                .as_ref()
                                .and_then(|r| r.context)
                        })
                        .unwrap();
                    debug_assert_eq!(derive_legacy_context(model, &self.cpu), Ok(context));
                    execution.sync_paged_class(&self.cpu, model, true, context);
                    return Ok(context);
                }
            }
            if let Some(context) = execution.reselect_recent(&self.cpu, model) {
                return Ok(context);
            }
        }
        let context = match self.legacy_context_for_run() {
            Ok(context) => context,
            Err(exit) => {
                self.legacy_execution
                    .as_mut()
                    .unwrap()
                    .paged_walk_failed(&self.cpu, model);
                return Err(exit);
            }
        };
        let execution = self.legacy_execution.as_mut().unwrap();
        if context.paging_enabled {
            execution.sync_paged_class(&self.cpu, model, true, context);
        } else {
            execution.sync_class(&self.cpu, model, true, context.segment_class);
            execution.forget_paged_selection();
        }
        if paged && context.paging_enabled && execution.task_switch.context().is_none() {
            execution.keep_context(&self.cpu, context);
        }
        Ok(context)
    }

    /// After a handoff served inside the run: whether the selected identity
    /// is still the live state's, and if not, the context derived again and
    /// selected (unforced) as the dispatcher's reselection would. The paging
    /// identity compares its stamp again in either case (xj-to9.59).
    #[cold]
    #[inline(never)]
    fn reselect_after_handoff(&mut self, context: &mut MachineContext) -> Result<(), Exit> {
        let model = self.legacy_model.expect("legacy model");
        let execution = self.legacy_execution.as_mut().unwrap();
        execution.on(crate::vm::invalidation::Event::Selection);
        if context.paging_enabled {
            execution.forget_segment_classes();
        }
        let class = context.segment_class;
        if execution.task_switch.context().is_none()
            && execution.stamp.as_ref().is_some_and(|stamp| {
                if LegacyContextStamp::reduced(&self.cpu, class) {
                    // A Flat32 identity names only the D/B bits, so the
                    // class holds only while CS, DS, ES and SS still prove
                    // flat (`derive_context`). A Flat32 walk continues past
                    // a data-segment load only while it does
                    // (`reload_continues`); checked here as well, not
                    // assumed of the walk. A Checked identity names neither
                    // the data caches nor the selectors that decide between
                    // Checked, Direct and Segmented (`derive_context`): a
                    // Checked walk that reloaded a data segment derives the
                    // class again.
                    class != crate::SegmentClass::Checked
                        && stamp.is_reduced_identity(&self.cpu, model, class)
                        && (class != crate::SegmentClass::Flat32 || flat32_segments(&self.cpu))
                } else {
                    stamp.is_identity_of(&self.cpu, model)
                }
            })
        {
            return Ok(());
        }
        *context = self.legacy_context_for_run()?;
        self.legacy_execution
            .as_mut()
            .unwrap()
            .sync_for_context(&self.cpu, model, false, *context);
        Ok(())
    }

    /// A queued A20 change applied inside the run, at an interruption point
    /// (`apply_pending_a20`): the selected identity names the line, so the
    /// dispatcher selects again before the next fetch, as after a served OUT
    /// that changed it at once (`reselect_after_handoff`), and the bus proof
    /// is derived again (xj-to9.148). A twenty-bit model queues no change.
    #[cold]
    #[inline(never)]
    pub(super) fn apply_pending_a20_in_run(
        &mut self,
        context: &mut MachineContext,
        direct_bus: &mut bool,
    ) -> Result<(), Exit> {
        debug_assert!(!self.twenty_bit_model());
        self.apply_pending_a20();
        *direct_bus = raw_direct(&self.cpu);
        self.reselect_after_handoff(context)
    }

    #[inline(always)]
    pub(super) fn warm_machine_context(
        &mut self,
        limit: Option<u64>,
        retry_validated: bool,
    ) -> Option<MachineContext> {
        if limit != Some(0)
            && (!self.cpu.mmio_retry_active || retry_validated)
            && self.cpu.task_debug_trap == 0
            && self.cpu.rip <= u64::from(u32::MAX)
        {
            let execution = self.legacy_execution.as_mut().unwrap();
            if !execution.shutdown
                && if retry_validated {
                    execution.event_retry.is_none() && execution.task_switch.context().is_none()
                } else {
                    !execution.has_continuation()
                }
            {
                if let Some(context) =
                    execution.validated_context(&self.cpu, self.legacy_model.unwrap())
                {
                    if context.generation == CpuGeneration::I386
                        && self.cpu.debug_test_registers
                            [crate::legacy::DebugTestRegister::Dr7 as usize]
                            & 0x20ff
                            != 0
                    {
                        return None;
                    }
                    if context.segment_class == crate::SegmentClass::Direct {
                        execution.task_switch.committed = false;
                        execution.task_switch.completed = false;
                    }
                    return Some(context);
                }
            }
        }
        None
    }

    #[cold]
    #[inline(never)]
    pub(super) fn prepare_machine_entry_cold(
        &mut self,
        limit: Option<u64>,
    ) -> Result<MachineContext, Exit> {
        self.prepare_machine_entry::<false>(limit)
    }
    #[cold]
    #[inline(never)]
    pub(super) fn prepare_machine_entry_bound(
        &mut self,
        limit: Option<u64>,
    ) -> Result<MachineContext, Exit> {
        self.prepare_machine_entry::<true>(limit)
    }
    #[inline(always)]
    fn prepare_machine_entry<const BOUND: bool>(
        &mut self,
        limit: Option<u64>,
    ) -> Result<MachineContext, Exit> {
        self.validate_legacy_debug_state()?;
        if limit != Some(0) && self.cpu.mmio_retry_active {
            self.abandon_edited_paged_retry();
        }
        // Decision-24: edited state abandons the entire owned operation before
        // entry validation can reject its deliberately unfinished segment caches.
        // A zero-budget probe leaves continuations and completion inputs intact.
        if limit != Some(0)
            && (self
                .legacy_execution
                .as_ref()
                .unwrap()
                .event_owner
                .as_ref()
                .is_some_and(|owner| !owner.matches(&self.cpu))
                || (self.cpu.mmio_retry_active
                    && self
                        .legacy_execution
                        .as_ref()
                        .unwrap()
                        .instruction_retry
                        .as_ref()
                        .is_some_and(|retry| {
                            !retry.stamp.matches(&self.cpu, self.legacy_model.unwrap())
                                || retry.ip != self.cpu.rip
                                || retry.mxcsr_mode
                                    != self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK
                        }))
                || self
                    .legacy_execution
                    .as_mut()
                    .unwrap()
                    .task_switch
                    .abandon_if_changed(&self.cpu))
        {
            self.legacy_execution.as_mut().unwrap().instruction_retry = None;
            self.legacy_execution.as_mut().unwrap().task_switch.reset();
            self.abandon_legacy_event();
            self.cpu.clear_mmio_parts();
            self.cpu.pending_mmio = None;
            self.cpu.pending_mmio_write = false;
            self.cpu.mmio_parts_len = 0;
            self.cpu.mmio_parts_rip = 0;
            self.cpu.mmio_retry_active = false;
            self.cpu.mmio_retry_cs = 0;
            self.apply_pending_a20();
        }
        // Ownership and paged transaction inputs have been checked above. Reuse
        // only the decode context; the retry still executes its retained IR and
        // transfer ledger (spec.md §5.2). Public edits keep the cold path.
        if self.cpu.mmio_retry_active
            && self.cpu.owns_mmio_retry(self.cpu.rip)
            && self
                .legacy_execution
                .as_ref()
                .unwrap()
                .instruction_retry
                .is_some()
        {
            if BOUND {
                // The retry's full stamp was checked above, including the inputs
                // of a paged transaction. Its retained instruction keeps the
                // selected decode context. Do not compare the older entry stamp
                // again: selection is checked before a subsequent instruction.
                let execution = self.legacy_execution.as_mut().unwrap();
                if !execution.shutdown
                    && execution.event_retry.is_none()
                    && execution.task_switch.context().is_none()
                    && self.cpu.task_debug_trap == 0
                    && self.cpu.rip <= u64::from(u32::MAX)
                {
                    if let Some((_, context, epoch)) = execution.validated.as_ref() {
                        if *epoch == execution.context_epoch {
                            let context = *context;
                            if context.segment_class == crate::SegmentClass::Direct {
                                execution.task_switch.committed = false;
                                execution.task_switch.completed = false;
                            }
                            return Ok(context);
                        }
                    }
                }
            }
            if let Some(context) = self.warm_machine_context(limit, true) {
                return Ok(context);
            }
        }
        let context = self.legacy_context_for_run()?;
        if limit == Some(0) {
            return Err(Exit::BudgetExhausted);
        }
        // spec.md §17.10: a latched NMI ends shutdown unless NMI is blocked;
        // the dispatcher's first boundary admits only that NMI.
        if self.legacy_execution.as_ref().unwrap().shutdown
            && (self.exit_request.word.load(Ordering::Relaxed) & NMI_EDGE == 0
                || self.nmi_state & NMI_BLOCKED != 0)
        {
            return Err(Exit::Shutdown { addr: self.cpu.rip });
        }
        // Decision-16 §§1,3: validate CS:RIP ownership before execution,
        // while leaving every completion slot untouched at zero budget.
        if self.cpu.mmio_retry_active && !self.cpu.owns_mmio_retry(self.cpu.rip) {
            self.cpu.clear_mmio_parts();
        }
        let execution = self.legacy_execution.as_mut().unwrap();
        if !self.cpu.mmio_retry_active && execution.task_switch.context().is_none() {
            execution.instruction_retry = None;
        }
        if let Some(event) = execution.event_retry.filter(|event| {
            (u64::from(event.ip) != self.cpu.rip || event.cs != self.cpu.cs)
                && execution.task_switch.context().is_none()
        }) {
            self.release_legacy_event_boundary();
            // spec.md §17.10: a released NMI is latched again, unblocked; a
            // released exception after a faulting NMI delivery unblocks.
            self.undo_nmi(&event, true);
            self.apply_pending_a20();
        }
        if context.segment_class == crate::SegmentClass::Direct {
            // Direct has no task continuation and shared blocks cannot start a
            // task switch. A Checked transition back starts a fresh execute()
            // attempt, which also clears these stale completion flags.
            let task_switch = &mut self.legacy_execution.as_mut().unwrap().task_switch;
            task_switch.committed = false;
            task_switch.completed = false;
        }
        self.legacy_execution
            .as_mut()
            .unwrap()
            .direct_proofs
            .clear();
        self.legacy_execution.as_mut().unwrap().sync_for_context(
            &self.cpu,
            self.legacy_model.unwrap(),
            false,
            context,
        );
        let execution = self.legacy_execution.as_mut().unwrap();
        execution.validated_direct_bus = raw_direct(&self.cpu);
        execution.validated = Some((
            LegacyContextStamp::new(&self.cpu, self.legacy_model.unwrap()),
            context,
            execution.context_epoch,
        ));
        Ok(context)
    }

    // An exhausted budget with no retry, task switch or A20 change pending
    // has nothing to finish: tested at the run's return, the rest out of
    // line (xj-to9.66).
    #[inline(always)]
    pub(super) fn finish_machine_run<const EXTERNAL: bool>(&mut self, result: &mut StepRun) {
        if matches!(result.stop, StepStop::Exit(Exit::BudgetExhausted))
            && !self.cpu.mmio_retry_active
        {
            let execution = self.legacy_execution.as_ref().unwrap();
            if execution.task_switch.context().is_none()
                && execution.instruction_retry.is_none()
                && execution.pending_a20_enabled.is_none()
            {
                return;
            }
        }
        if EXTERNAL {
            self.finish_external_machine_exit(result);
        } else {
            self.finish_machine_exit(result);
        }
    }

    // Preserve the ordinary exit helper's identity and optimize its fixed policy.
    #[inline(never)]
    fn finish_machine_exit(&mut self, result: &mut StepRun) {
        self.finish_machine_exit_body::<false>(result);
    }
    #[cold]
    #[inline(never)]
    fn finish_external_machine_exit(&mut self, result: &mut StepRun) {
        self.finish_machine_exit_body::<true>(result);
    }
    #[inline(always)]
    fn finish_machine_exit_body<const EXTERNAL: bool>(&mut self, result: &mut StepRun) {
        if let StepStop::Exit(Exit::Device(crate::DeviceStop::Fault { .. })) = &result.stop {
            let mut underlying = StepRun {
                steps: result.steps,
                stop: StepStop::Exit(self.device_request().expect("fault request").handoff()),
            };
            self.finish_machine_run::<EXTERNAL>(&mut underlying);
            return;
        }
        if matches!(
            result.stop,
            StepStop::Exit(Exit::MmioRead { .. } | Exit::MmioWrite { .. })
        ) {
            self.device_cpu_mut().mmio = true;
            if EXTERNAL {
                let StepStop::Exit(exit) = &result.stop else {
                    unreachable!()
                };
                self.offer_external_mmio::<true>(None, exit);
            }
        }
        // The Machine bus handoff exposes only this transfer's bytes, including
        // stores whose source register or split operand contains higher bits.
        if let StepStop::Exit(Exit::MmioWrite { size, value, .. }) = &mut result.stop {
            *value &= u64::MAX >> (8 * (8 - *size));
        }
        self.cpu.finish_mmio_retry(match &result.stop {
            StepStop::Exit(exit) => Some(exit),
            StepStop::IrqReady => None,
        });
        if !self.cpu.mmio_retry_active
            && self
                .legacy_execution
                .as_ref()
                .unwrap()
                .task_switch
                .context()
                .is_none()
        {
            self.legacy_execution.as_mut().unwrap().instruction_retry = None;
        }
        self.apply_pending_a20();
        if let StepStop::Exit(exit) = &result.stop {
            // Retry bookkeeping above is engine-owned. Seal the state actually
            // returned to the embedder, allowing only this exit's completion.
            self.legacy_execution
                .as_mut()
                .unwrap()
                .task_switch
                .seal_exit(&self.cpu, exit);
            let execution = self.legacy_execution.as_mut().unwrap();
            execution.event_owner = execution
                .event_retry
                .filter(|event| event.origin.vm)
                .map(|_| crate::interp::legacy::tasks::Owner::at_exit(&self.cpu, exit));
        }
    }

    fn deliver_legacy_event<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        context: MachineContext,
        event: PendingEvent,
    ) -> Result<(), Exit> {
        let _operand_scope = if context.generation != CpuGeneration::I8086
            && !self.cpu.machine_operand_view.is_active()
        {
            let view = self.begin_operand_view(vm);
            // SAFETY: this exclusive helper retains the CPU and boxed view.
            Some(unsafe {
                crate::jit_abi::machine::OperandScope::enter(std::ptr::addr_of_mut!(self.cpu), view)
            })
        } else {
            None
        };

        if context.paging_enabled {
            let delivered =
                self.deliver_legacy_event_impl::<ROUTED, ORDER, true>(vm, context, event);
            if delivered.is_err() {
                self.legacy_execution
                    .as_mut()
                    .unwrap()
                    .paged_walk_failed(&self.cpu, self.legacy_model.unwrap());
            }
            return delivered;
        }
        self.deliver_legacy_event_impl::<ROUTED, ORDER, false>(vm, context, event)
    }

    fn deliver_legacy_event_impl<const ROUTED: bool, const ORDER: u8, const PAGED: bool>(
        &mut self,
        vm: &Vm,
        mut context: MachineContext,
        mut event: PendingEvent,
    ) -> Result<(), Exit> {
        if context.generation == CpuGeneration::I8086 {
            return self.deliver_event20::<ROUTED, ORDER>(vm, event);
        }
        if context.generation == CpuGeneration::I386
            && matches!(event.source, EventSource::SingleStep)
        {
            // 80386 PRM §12.2.3 pp. 12-4–5: single-step sets BS;
            // DR6 status bits are sticky, including B0–B3, BD and BT.
            self.cpu.debug_test_registers[crate::legacy::DebugTestRegister::Dr6 as usize] |=
                1 << 14;
        }
        self.legacy_execution.as_mut().unwrap().rep_flags = None;
        self.legacy_execution
            .as_mut()
            .unwrap()
            .direct_proofs
            .clear();
        // Decision-23 §5: processor exceptions can be exposed without delivery.
        if context.regime != MachineRegime::Real
            && self.exception_delivery == crate::ExceptionDelivery::Outward
            && matches!(event.source, EventSource::SingleStep)
        {
            self.release_legacy_event_boundary();
            let mut metadata = crate::fault::FaultMetadata::architectural_exception(
                self.cpu.rip,
                u64::from(event.ip),
                1,
                crate::fault::FaultClass::Trap,
                crate::fault::ErrorCode::NoCode,
            );
            metadata.path = crate::fault::FaultPath::Interpreter;
            return Err(Exit::exception(self.cpu.rip, 1).with_fault_metadata(metadata));
        }
        // Event priority, highest first (debug-register events remain unimplemented):
        // I286 PRM §5.2.1.1, Table 5-1 p. 5-4: instruction exception,
        // single step, NMI, processor-extension segment overrun, INTR.
        // 80386 PRM §9.3, Table 9-2 p. 9-4: non-debug faults, taken
        // INTO/INT n/INT 3, debug traps for this instruction, debug faults
        // for the next instruction, NMI, INTR. Faulting attempts never reach
        // this post-instruction TF delivery; taken software INT suppresses it.
        // I286 PRM §9.7.1 p. 9-14; 80386 PRM §12.3.1.4 p. 12-8:
        // finish single-step delivery before examining lower-priority external
        // interrupts, which may be serviced before the first handler instruction.
        // Interrupt gates clear IF; trap gates retain its prior value.
        // The dispatcher checks a latched NMI after this delivery and before
        // the handler's first instruction, independently of IF (80386 PRM
        // §9.2.2 p. 9-3; spec.md §17.10).
        let (vector, error_code) = loop {
            let (vector, error_code, fault) = match event.source {
                EventSource::SingleStep => (1, None, false),
                EventSource::Irq(vector) => (vector, None, false),
                EventSource::Exception { vector, error_code } => (vector, error_code, true),
                // I286 PRM §9.2 p. 9-3, Table 9-3 p. 9-9; 80386 PRM Table 9-1
                // p. 9-2: vector 2, no error code. External: CPL and gate DPL
                // are not checked (I286 PRM §9.4 p. 9-4).
                EventSource::Nmi { .. } => (2, None, false),
            };
            let delivery = crate::legacy::LegacyEvent {
                vector,
                saved_ip: event.ip,
                software: false,
                external: true,
                error_code,
                fault,
            };
            let result = if PAGED {
                let execution = self.legacy_execution.as_mut().unwrap();
                let state = execution.paging.get_or_insert_with(Default::default);
                state.reconcile(
                    vm,
                    &self.cpu,
                    self.legacy_model.unwrap(),
                    context.segment_class,
                    None,
                );
                if !self.cpu.mmio_retry_active {
                    state.event_transaction = None;
                }
                crate::interp::legacy::paging::deliver_interrupt::<ROUTED, ORDER>(
                    &mut self.cpu,
                    &vm.mem,
                    context,
                    delivery,
                    &mut execution.task_switch,
                    &mut state.event_transaction,
                    &state.tlb,
                )
            } else {
                crate::interp::legacy::deliver_interrupt::<ROUTED, ORDER>(
                    &mut self.cpu,
                    &vm.mem,
                    context,
                    delivery,
                    &mut self.legacy_execution.as_mut().unwrap().task_switch,
                )
            };
            match result {
                // A real-address frame holds no error code (SDM Vol 3B
                // §23.1.4); a protected one, gate or task, holds the event's.
                Ok(()) => {
                    break (
                        vector,
                        error_code.filter(|_| context.regime != MachineRegime::Real),
                    )
                }
                Err(exit) => {
                    let committed = self
                        .legacy_execution
                        .as_ref()
                        .unwrap()
                        .task_switch
                        .committed;
                    if committed {
                        // Commit transfers ownership to the task continuation.
                        // A fresh IRQ queued during a later handoff stays queued.
                        self.consume_legacy_irq(&mut event);
                        context = crate::interp::legacy::tasks::fault_context(
                            &self.cpu,
                            context.generation,
                        );
                        event.ip = self.cpu.rip as u32;
                        event.cs = self.cpu.cs;
                    }
                    self.cpu.finish_mmio_retry(Some(&exit));
                    // An accepted event owns its continuation through every
                    // bus handoff and engine refusal, until completion or fault.
                    let execution = self.legacy_execution.as_mut().unwrap();
                    execution.event_retry = (execution.task_switch.context().is_some()
                        || matches!(
                            &exit,
                            Exit::MmioRead { .. }
                                | Exit::MmioWrite { .. }
                                | Exit::UnmappedMemory { .. }
                        ))
                    .then_some(event);
                    let completed = execution.task_switch.completed;
                    if execution.event_retry.is_none() {
                        // A nonresumable exit releases the abandoned boundary,
                        // including inhibition inherited from STI/MOV/POP SS.
                        self.release_legacy_event_boundary();
                    }
                    if completed {
                        if self.delivery_log.is_some()
                            && (event.origin.vm || self.cpu.rflags_system & (1 << 17) != 0)
                        {
                            self.record_delivery(
                                vector,
                                delivery_kind(event.source),
                                event.origin,
                                error_code,
                                Interrupted::Captured,
                            );
                        }
                        self.finish_legacy_event(event, Some(&exit));
                        return Err(exit);
                    }
                    if !matches!(exit, Exit::Exception { .. }) {
                        if self
                            .legacy_execution
                            .as_ref()
                            .unwrap()
                            .event_retry
                            .is_none()
                        {
                            // A nonresumable refusal: as a queued IRQ stays
                            // queued, an NMI is latched again; after a faulting
                            // NMI delivery, its blocking ends (spec.md §17.10).
                            self.undo_nmi(&event, true);
                        }
                        // Accepted delivery owns its inputs through bus handoffs.
                        return Err(exit);
                    }
                    self.apply_pending_a20();
                    if context.regime == MachineRegime::Real
                        && self.exception_delivery == crate::ExceptionDelivery::Outward
                    {
                        // Real-address Outward contract: the fault is returned and a
                        // pending IRQ stays queued for the next IF check; an NMI
                        // is latched again (spec.md §17.10).
                        self.undo_nmi(&event, true);
                        return Err(exit);
                    }
                    self.consume_legacy_irq(&mut event);
                    if self.exception_delivery == crate::ExceptionDelivery::Outward {
                        // 386 PRM Table 9-6 note 3 p. 9-20: the NMI is lost; no
                        // guest handler will IRET (spec.md §17.10).
                        self.undo_nmi(&event, false);
                        return Err(exit);
                    }
                    let next = exception_source(&exit).expect("architectural exception");
                    // I286 PRM §9.6.2 p. 9-10; I386 PRM §9.8.8,
                    // Tables 9-3/9-4 p. 9-13 (scan checked): delivery of #DF
                    // that faults stops the processor until reset. An NMI
                    // taken out of shutdown whose delivery faults re-enters
                    // it, still blocked: only reset ends it (I286 PRM §9.6.2
                    // p. 9-10; SDM Vol 3A §7.15 p. 7-37; spec.md §17.10).
                    // Any other NMI is benign: the fault is delivered
                    // serially and the NMI is lost, still blocked (I286 PRM
                    // §9.6.2 p. 9-10; 386 PRM Table 9-3 p. 9-13).
                    if !committed
                        && matches!(
                            event.source,
                            EventSource::Exception { vector: 8, .. }
                                | EventSource::Nmi { shutdown: true }
                        )
                    {
                        self.legacy_execution.as_mut().unwrap().shutdown = true;
                        return Err(Exit::Shutdown { addr: self.cpu.rip });
                    }
                    // The serial exception carries the lost NMI's blocking
                    // (spec.md §17.10).
                    event.after_nmi |= matches!(event.source, EventSource::Nmi { .. });
                    // 286 PRM §9.6.4 p. 9-11; 386 PRM §7.5 p. 7-8:
                    // descriptor faults after a task switch start a new task's
                    // exception, rather than combining with the old task's event.
                    event.source =
                        if !committed && double_fault(context.generation, event.source, next) {
                            EventSource::Exception {
                                vector: 8,
                                error_code: Some(0),
                            }
                        } else {
                            next
                        };
                    if committed {
                        // The exception belongs to the new task: its frame
                        // holds the new task's CS:IP (spec.md §17.10,
                        // Delivery log).
                        event.origin = self.delivery_origin(event.cs, event.ip);
                    }
                }
            }
        };
        if self.delivery_log.is_some() {
            self.record_delivery(
                vector,
                delivery_kind(event.source),
                event.origin,
                error_code,
                Interrupted::Captured,
            );
        }
        self.finish_legacy_event(event, None);
        Ok(())
    }

    /// Record a delivery that completed and that the dispatch loop continues
    /// from. True at the `DELIVERY_STALL_LIMIT`th one with no instruction
    /// retired since the first; the count then starts again.
    #[cold]
    #[inline(never)]
    fn delivery_stalled(&mut self) -> bool {
        let retired = self.retired;
        let execution = self.legacy_execution.as_mut().unwrap();
        if execution.stall_count == 0 || execution.stall_retired != retired {
            execution.stall_retired = retired;
            execution.stall_count = 0;
        }
        execution.stall_count += 1;
        if execution.stall_count < DELIVERY_STALL_LIMIT {
            return false;
        }
        execution.stall_count = 0;
        true
    }

    // The record origin of a delivery that saves `cs:ip` now (spec.md
    // §17.10, Delivery log), with the CS base and CPL in effect. The
    // twenty-bit models keep no descriptor cache: their base is CS × 16 (8086
    // Family UM §2.3 p. 2-12).
    pub(super) fn delivery_origin(&self, cs: u16, ip: u32) -> Origin {
        if self.twenty_bit_model() {
            Origin {
                cs,
                ip,
                cs_base: u32::from(cs) << 4,
                cpl: 0,
                vm: false,
            }
        } else {
            Origin {
                cs,
                ip,
                cs_base: self.cpu.legacy.segments[SegmentId::Cs as usize].base,
                cpl: self.cpu.legacy.cpl,
                vm: self.cpu.rflags_system & (1 << 17) != 0,
            }
        }
    }

    // Append a delivery of `vector` from `origin` that has just entered its
    // handler to the delivery log (spec.md §17.10, Delivery log), with the
    // interrupted registers from `interrupted` when the log records them.
    // Called only while the log is enabled.
    #[cold]
    #[inline(never)]
    pub(super) fn record_delivery(
        &mut self,
        vector: u8,
        kind: crate::DeliveryKind,
        origin: Origin,
        error_code: Option<u32>,
        interrupted: Interrupted,
    ) {
        let twenty = self.twenty_bit_model();
        let regs = self
            .delivery_log
            .as_ref()
            .is_some_and(|log| log.options().records_registers())
            .then(|| match interrupted {
                Interrupted::Captured => self.legacy_execution.as_ref().unwrap().task_switch.regs,
                // 8086 Family UM §2.6 pp. 2-25–28: the frame is three words
                // below the interrupted SP.
                Interrupted::Frame20 { flags } => Some(crate::delivery_log::regs_at(
                    &self.cpu,
                    crate::CpuGeneration::I8086,
                    u32::from(flags),
                    self.cpu.gpr[4].wrapping_add(6),
                )),
            })
            .flatten()
            .map(Box::new);
        // 8086 Family UM §2.2 p. 2-7: a twenty-bit IP is a sixteen-bit offset.
        let ip = if twenty {
            origin.ip & 0xffff
        } else {
            origin.ip
        };
        let linear = origin.cs_base.wrapping_add(ip);
        let record = crate::DeliveryRecord {
            vector,
            kind,
            saved_cs: origin.cs,
            saved_ip: ip,
            // 8086 Family UM §2.8 p. 2-68: twenty address bits.
            saved_linear: if twenty { linear & 0xfffff } else { linear },
            error_code,
            cpl_before: origin.cpl,
            cpl_after: if twenty { 0 } else { self.cpu.legacy.cpl },
            retired: self.retired,
            regs,
            virtual_8086_before: origin.vm,
            virtual_8086_after: !twenty && self.cpu.rflags_system & (1 << 17) != 0,
        };
        if let Some(log) = &mut self.delivery_log {
            log.push(record);
        }
    }

    // The software interrupt the unit just walked took, as the walk itself
    // reported it (spec.md §17.10, Delivery log). An 80286/80386 INT marks
    // its outcome and leaves the origin it read in the task-switch state; a
    // twenty-bit INT, INT 3, INTO, CHKIND or BRKEM writes the vector and the
    // CS:IP its frame holds into the op's `taken` temporary once the frame is
    // written (`legacy::report_interrupt20`). Called only while the log is
    // enabled, after every unit: no scan of the block's ops.
    #[cold]
    #[inline(never)]
    fn record_unit(
        &mut self,
        twenty: bool,
        ir: &IrBlock,
        progress: &crate::interp::legacy::Progress,
    ) {
        let (vector, origin, interrupted) = if twenty {
            let taken = |op: &IrOp| match op {
                IrOp::Legacy(
                    crate::legacy::LegacyOp::Interrupt20 { taken, .. }
                    | crate::legacy::LegacyOp::CheckIndex20 { taken, .. }
                    | crate::legacy::LegacyOp::Brkem20 { taken, .. },
                ) => Some(*taken),
                _ => None,
            };
            // A lifted twenty-bit instruction ends with its terminator and the
            // walk marker (`lift::i8086::instruction`, `brkem`), and an
            // interrupt op is the terminator of its instruction, which ends
            // the block (`vm::i8086::resolve`): a block holds at most one, as
            // its last op but the marker.
            let at = ir.ops.len().wrapping_sub(2);
            debug_assert!(
                ir.ops
                    .iter()
                    .enumerate()
                    .all(|(i, op)| taken(op).is_none() || i == at),
                "a twenty-bit interrupt op that is not its block's last op before the walk marker"
            );
            // A walk that retired the whole block reached the op, which wrote
            // its report; one that stopped earlier left the temporary from an
            // earlier walk.
            if progress.retired != u64::from(ir.icount) {
                return;
            }
            let Some(taken) = ir.ops.get(at).and_then(taken) else {
                return;
            };
            let Some((vector, cs, ip, flags)) = self
                .interp_scratch
                .values
                .get(taken as usize)
                .and_then(|&report| crate::legacy::reported_interrupt20(report))
            else {
                return;
            };
            (
                vector,
                self.delivery_origin(cs, u32::from(ip)),
                Interrupted::Frame20 { flags },
            )
        } else {
            if !matches!(&progress.outcome, Some(Ok(outcome)) if outcome.software_interrupt) {
                return;
            }
            let delivered = self
                .legacy_execution
                .as_ref()
                .unwrap()
                .task_switch
                .software_interrupt;
            (
                delivered.vector,
                Origin {
                    cs: delivered.cs,
                    ip: delivered.ip,
                    cs_base: delivered.cs_base,
                    cpl: delivered.cpl,
                    vm: delivered.vm,
                },
                Interrupted::Captured,
            )
        };
        self.record_delivery(
            vector,
            crate::DeliveryKind::Software,
            origin,
            None,
            interrupted,
        );
    }

    fn consume_legacy_irq(&mut self, event: &mut PendingEvent) {
        if !event.irq_consumed {
            if let EventSource::Irq(vector) = event.source {
                if self.pending_irq == Some(vector) {
                    self.pending_irq = None;
                }
                event.irq_consumed = true;
            }
        }
    }

    fn release_legacy_event_boundary(&mut self) {
        // Decision-24: an abandoned event owns no future inhibition or trap.
        // Clear private boundary state; architectural TF belongs to CpuState.
        let execution = self.legacy_execution.as_mut().unwrap();
        execution.event_retry = None;
        execution.event_owner = None;
        execution.handoff_service &= !HANDOFF_DEBUG;
        self.sti_shadow = false;
        self.ss_shadow = 0;
    }

    fn abandon_legacy_event(&mut self) {
        if let Some(mut event) = self.legacy_execution.as_mut().unwrap().event_retry.take() {
            self.consume_legacy_irq(&mut event);
            // spec.md §17.10: an abandoned NMI, or exception after a faulting
            // NMI delivery, is consumed and leaves no blocking.
            self.undo_nmi(&event, false);
        }
        self.release_legacy_event_boundary();
    }

    fn finish_legacy_event(&mut self, mut event: PendingEvent, exit: Option<&Exit>) {
        self.consume_legacy_irq(&mut event);
        self.release_legacy_event_boundary();
        self.cpu.finish_mmio_retry(exit);
        self.apply_pending_a20();
        if self.twenty_bit_model() {
            return;
        }
        if self.cpu.legacy.cr0 & (1 << 31) != 0
            && crate::interp::legacy::paging::optimization_enabled(
                crate::interp::legacy::paging::SINGLE_PASS,
            )
        {
            let execution = self.legacy_execution.as_mut().unwrap();
            // Restoring entry CPU inputs after delivery must also reselect
            // their namespace, even when the context epoch did not advance.
            execution.validated = None;
            execution.on(crate::vm::invalidation::Event::Selection);
            // A later restore of the incoming image must not revive its validated context.
            execution.advance_epoch();
            execution.forget_segment_classes();
        } else {
            let class = self
                .legacy_context_for_run()
                .map_or(crate::SegmentClass::Checked, |context| {
                    context.segment_class
                });
            self.legacy_execution.as_mut().unwrap().sync_class(
                &self.cpu,
                self.legacy_model.unwrap(),
                true,
                class,
            );
            if self.cpu.legacy.cr0 & (1 << 31) != 0 {
                self.legacy_execution
                    .as_mut()
                    .unwrap()
                    .forget_paged_selection();
            }
        }
    }

    fn route_legacy_exception<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        context: MachineContext,
        exit: Exit,
    ) -> Result<(), Exit> {
        if self.exception_delivery != crate::ExceptionDelivery::InGuest {
            return Err(exit);
        }
        let Some(source) = exception_source(&exit) else {
            return Err(exit);
        };
        self.cpu.finish_mmio_retry(Some(&exit));
        self.legacy_execution.as_mut().unwrap().instruction_retry = None;
        self.apply_pending_a20();
        let ip = exit
            .fault_metadata()
            .map_or(self.cpu.rip, |m| m.saved_rip()) as u32;
        self.deliver_legacy_event::<ROUTED, ORDER>(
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

    /// `StepOptions::with_stop_when_irq_ready` stops at the first boundary
    /// where `irq_ready` holds, which needs IF = 1 (SDM Vol 3A §7.8.1,
    /// `irq_delivery_ready`). With IF = 0 no boundary before one where an
    /// instruction sets IF can stop, so when the option is the boundary's
    /// only one-step term the Machine dispatcher runs whole blocks: every
    /// other term of `machine_boundary`'s `one_step` is clear, and no queued
    /// paging invalidation (`Run::single_step`) or host request or NMI edge
    /// (`External::OneStep`, both of which set `one_step` after this) is
    /// pending. A block that can set IF before its last instruction runs one
    /// unit (`stop_when_ready_capped`), and the boundary is derived again
    /// after every turn; an IF a turn's last instruction sets is seen at the
    /// boundary after it, where the service step tests it, and a compiled
    /// block that sets IF returns there (`RET_MACHINE_BOUNDARY`) (xj-to9.79).
    /// Out of line: no other run reaches it.
    #[cold]
    #[inline(never)]
    fn lift_stop_one_step<const SINGLE: bool>(&self, boundary: &mut MachineBoundary) {
        if boundary.one_step
            && !SINGLE
            && !self.cpu.flags.if_
            && !boundary.single_step
            && !boundary.irq_pending
            && !self.sti_shadow
            && self.ss_shadow & SS_HOLD == 0
            && self
                .legacy_execution
                .as_ref()
                .is_some_and(|e| e.pending_a20_enabled.is_none())
            && !self.device_cpu().invalidate
            && self.exit_request.word.load(Ordering::Relaxed) & (EXIT_REQUESTED | NMI_EDGE) == 0
        {
            boundary.one_step = false;
        }
    }

    /// Whether a stop-when-ready Machine turn's block runs one unit
    /// (`may_set_if_before_last`, as `Run::cap` caps under INTR).
    #[cold]
    #[inline(never)]
    fn stop_when_ready_capped(&self, ir: &IrBlock, walk: BlockWalk) -> bool {
        may_set_if_before_last(ir, walk)
    }

    #[inline]
    fn machine_pending_io(&self, task_pending: bool) -> bool {
        task_pending
            || self.cpu.mmio_retry_active
            || self.cpu.pending_port_in.is_some()
            || self.cpu.pending_mmio.is_some()
            || self.cpu.pending_mmio_write
            || self.cpu.port_string_in.is_some()
    }

    #[inline]
    fn machine_boundary<const SINGLE: bool, const KIND: u8>(
        &self,
        options: StepOptions,
    ) -> MachineBoundary {
        let execution = self.legacy_execution.as_ref().unwrap();
        let task_pending = execution.task_switch_pending();
        // I286 PRM §9.7.1 p. 9-14; 80386 PRM §12.3.1.4 p. 12-8:
        // TF changes only at an instruction/event boundary. Task continuations
        // retain the sample from their original instruction.
        let single_step = if task_pending {
            execution
                .task_switch
                .single_step()
                .unwrap_or(self.cpu.rflags_system & 0x100 != 0)
        } else {
            self.cpu.rflags_system & 0x100 != 0
        };
        let irq_pending = self.pending_irq.is_some();
        let a20_pending = execution.pending_a20_enabled.is_some();
        // A twenty-bit model is never blocked (`nmi.rs`).
        let compiled_epilogue =
            a20_pending || (KIND != super::DIRECT20_DISPATCH && self.nmi_state != 0);
        MachineBoundary {
            task_pending,
            single_step,
            irq_pending,
            // An enabled delivery log reads each unit's software interrupt in
            // the epilogue (`record_unit`).
            cold_epilogue: compiled_epilogue || self.delivery_log.is_some(),
            compiled_epilogue,
            one_step: SINGLE
                || single_step
                || self.sti_shadow
                || self.ss_shadow & SS_HOLD != 0
                || (irq_pending && self.cpu.flags.if_)
                || a20_pending
                || options.stop_when_irq_ready,
            service: self.cpu.port_string_in.is_some()
                || execution.handoff_service != 0
                || execution.event_retry.is_some()
                || irq_pending
                || options.stop_when_irq_ready,
            // A one-step budget already caps execution and forces refresh.
            // Its I/O eligibility is queried only when a host request exists.
            pending_io: !SINGLE && self.machine_pending_io(task_pending),
            instruction_retry: execution.instruction_retry.is_some(),
            #[cfg(any(test, feature = "test-hooks"))]
            one_step_why: u8::from(SINGLE)
                | u8::from(a20_pending) << 1
                | u8::from(options.stop_when_irq_ready) << 2,
        }
    }

    // Service step: an INS element whose input was answered completes, which
    // ends both shadows and an MMIO retry; a queued A20 change applies, and the
    // boundary is derived again.
    #[inline(always)]
    fn finish_port_string<
        const ROUTED: bool,
        const ORDER: u8,
        const SINGLE: bool,
        const KIND: u8,
    >(
        &mut self,
        vm: &Vm,
        options: StepOptions,
        physical_mask: u32,
        boundary: &mut MachineBoundary,
        context: &mut MachineContext,
        direct_bus: &mut bool,
    ) -> Result<(), Exit> {
        if KIND == super::DIRECT20_DISPATCH {
            crate::interp::i8086::finish_port_input::<ROUTED, ORDER, false>(
                &mut self.cpu,
                &vm.mem,
                self.cpu_model,
            )
        } else if KIND == MACHINE_DISPATCH && self.cpu.legacy.cr0 & 0x8000_0000 != 0 {
            self.finish_paged_port_input::<ROUTED, ORDER>(vm)
        } else {
            crate::interp::legacy::finish_port_input::<ROUTED, ORDER>(
                &mut self.cpu,
                &vm.mem,
                physical_mask,
            )
        }?;
        self.sti_shadow = false;
        self.ss_shadow = 0;
        if self.cpu.mmio_retry_active {
            self.cpu.finish_mmio_retry(None);
        }
        if self
            .legacy_execution
            .as_ref()
            .unwrap()
            .pending_a20_enabled
            .is_some()
        {
            self.apply_pending_a20_in_run(context, direct_bus)?;
        }
        *boundary = self.machine_boundary::<SINGLE, KIND>(options);
        Ok(())
    }

    // A handoff's completed transfer releases its owned single-step trap.
    #[inline(always)]
    fn queue_port_debug(&mut self, task_pending: bool) {
        if !task_pending
            && self
                .legacy_execution
                .as_ref()
                .unwrap()
                .debug_handoff_pending()
            && self.cpu.pending_port_in.is_none()
            && self.cpu.port_string_in.is_none()
        {
            self.queue_debug_event();
        }
    }

    #[inline(always)]
    fn queue_debug_event(&mut self) {
        self.legacy_execution.as_mut().unwrap().handoff_service &= !HANDOFF_DEBUG;
        self.legacy_execution.as_mut().unwrap().event_retry = Some(PendingEvent {
            irq_consumed: false,
            software: false,
            after_nmi: false,
            source: EventSource::SingleStep,
            ip: self.cpu.rip as u32,
            cs: self.cpu.cs,
            origin: self.delivery_origin(self.cpu.cs, self.cpu.rip as u32),
        });
    }

    /// Prepare the interpreter view before entering the dispatcher. Its boxed
    /// execution storage stays fixed for the exclusive run, including tier-up.
    #[inline(always)]
    pub(super) fn begin_operand_view(
        &mut self,
        vm: &Vm,
    ) -> *const crate::jit_abi::machine::OperandView {
        let address = self.fault_entry.operand_view;
        debug_assert_ne!(address, 0);
        debug_assert_eq!(
            address,
            self.legacy_execution
                .as_mut()
                .unwrap()
                .operand_view_address(),
            "the run's operand view address must name its retained view"
        );
        // SAFETY: new_vcpu cached this address in its cold allocation. The
        // Execution and machine_jit boxes stay fixed for this vCPU's lifetime.
        let view = unsafe { &mut *(address as *mut crate::jit_abi::machine::OperandView) };
        view.begin_memory(&vm.mem);
        std::ptr::from_mut(view)
    }

    // Fix the completion policy before optimizing the large dispatch body.
    // Ordinary entries retain main's function identity and call graph.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_dispatch_policy<
        const ROUTED: bool,
        const DEFAULT: bool,
        const BOUNDED: bool,
        const KIND: u8,
        const STEPPED: bool,
        const STOP: bool,
        const ORDER: u8,
        const SINGLE: bool,
        const DEVICES: bool,
        const BOUND: bool,
    >(
        &mut self,
        vm: &Vm,
        budget: u64,
        fp_mode: &mut crate::jit_abi::fp::RunMode,
        origin: SharedReason,
        options: StepOptions,
        initial_context: Option<(MachineContext, Option<u64>)>,
        devices: &mut super::device::Run<'_>,
    ) -> DispatchResult {
        if BOUND {
            self.run_dispatch_bound::<ROUTED, DEFAULT, BOUNDED, KIND, STEPPED, STOP, ORDER, SINGLE, DEVICES>(vm, budget, fp_mode, origin, options, initial_context, devices)
        } else {
            self.run_dispatch::<ROUTED, DEFAULT, BOUNDED, KIND, STEPPED, STOP, ORDER, SINGLE, DEVICES>(vm, budget, fp_mode, origin, options, initial_context, devices)
        }
    }
}

// A literal policy lets ordinary dispatch compile with the same control flow
// as the unbound engine; completion-only borrows exist solely in its cold copy.
macro_rules! external_retry {
    (false, $retry:expr, $ordinary:expr) => {
        $ordinary
    };
    (true, $retry:expr, $ordinary:expr) => {
        match $retry {
            Some(found) => Ok(found),
            None => $ordinary,
        }
    };
}
macro_rules! external_only {
    (false, $($body:tt)*) => {};
    (true, $($body:tt)*) => { $($body)* };
}
macro_rules! external_value {
    (false, $retry:expr, $ordinary:expr) => {
        $ordinary
    };
    (true, $retry:expr, $ordinary:expr) => {
        $retry
    };
}
macro_rules! machine_dispatch {
    ($name:ident, $bound:tt) => {
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn $name<
        const ROUTED: bool,
        const DEFAULT: bool,
        const BOUNDED: bool,
        const KIND: u8,
        const STEPPED: bool,
        const STOP: bool,
        const ORDER: u8,
        const SINGLE: bool,
        const DEVICES: bool,
    >(
        &mut self,
        vm: &Vm,
        budget: u64,
        fp_mode: &mut crate::jit_abi::fp::RunMode,
        origin: SharedReason,
        options: StepOptions,
        initial_context: Option<(MachineContext, Option<u64>)>,
        devices: &mut super::device::Run<'_>,
    ) -> DispatchResult {
        if KIND == super::DIRECT20_DISPATCH {
            // This entry only admits the I8086-generation models; their mask
            // is constant, so keep the general model lookup off run entry.
            self.cpu.machine_flags_mask = crate::CpuModel::I8086.machine_flags_mask();
        } else if KIND != APPLICATION_DISPATCH {
            self.cpu.machine_flags_mask =
                vm.cpu_model.map_or(0, crate::CpuModel::machine_flags_mask);
        }
        // Epoch numbers belong to a domain. A vCPU used with another VM must
        // not carry predictions whose equal epoch names a different backend.
        let mut participant = if KIND == APPLICATION_DISPATCH {
            let lifetime = vm.cache.code_lifetime();
            if !Arc::ptr_eq(&self.fast_lifetime, &lifetime) {
                self.fast_clear();
                self.execution_participant = lifetime.participant();
                self.fast_epoch = lifetime.epoch();
                self.fast_lifetime = lifetime;
                self.code_space_reported = false;
            }
            Some(self.execution_participant.for_dispatch())
        } else {
            None
        };
        let mxcsr_mode = if DEFAULT { 0 } else { self.fast_mxcsr_mode };
        let mut shared_reason = origin;
        let mut blocks_run: u64 = 0;
        let exit_word_owner = Arc::clone(&self.exit_request.word);
        let exit_word: &AtomicU64 = &exit_word_owner;
        // Deliberately a LOCAL: taking it as a `&mut` parameter instead measured +5.4%
        // on the dispatch-micro bench, because the compiler stops treating it as one.
        let mut ctx = MemCtx::for_memory(&vm.mem);
        ctx.time_enabled = u64::from(vm.time_enabled);
        self.fault_entry.publish(&mut self.cpu, &mut ctx);
        if KIND == MACHINE_DISPATCH {
            // Compiled Machine stores test it (decision-29 §4, access helper).
            ctx.dispatch_word_ptr = exit_word as *const AtomicU64 as u64;
            // Decision-30 §2: compiled Flat32 blocks, in production or under
            // a test-only mode. A VM configured for neither tests one byte
            // per run; the rest is out of line (xj-to9.66).
            if vm.machine_compile_requested {
                ctx.ret_stack = self.begin_machine_compile(vm, options.stop_when_irq_ready);
            }
        }
        if KIND == MACHINE_DISPATCH {
            let view = self.begin_operand_view(vm);
            // SAFETY: the enclosing DispatchGuard retains the CPU and boxed
            // view, clearing this handle on return or unwind.
            unsafe {
                self.cpu.machine_operand_view.publish(view);
            }
        }
        if KIND == APPLICATION_DISPATCH {
            ctx.dispatch_word_ptr = exit_word as *const AtomicU64 as u64;
            // Hand compiled code this vcpu's shadow return stack. `self.ret_stack` is
            // boxed, so its address is stable for the whole run despite `&mut self`.
            ctx.ret_stack = std::ptr::addr_of_mut!(*self.ret_stack) as u64;
            // ...and the executed-instruction counter it charges into. Stable
            // for the run: `self` cannot move while this call is on the stack. Read only
            // by blocks the backend chose to emit accounting into.
            ctx.icount_ptr = std::ptr::addr_of_mut!(self.executed) as u64;
        }
        if (KIND == APPLICATION_DISPATCH || KIND == ALIAS_DISPATCH) && (!BOUNDED || budget != 0) {
            if let Err(exit) = self.finish_port_string_in::<ROUTED>(vm) {
                return if KIND == APPLICATION_DISPATCH {
                    DispatchResult::Application(Ok(exit))
                } else {
                    DispatchResult::Stepped(StepRun {
                        steps: 0,
                        stop: StepStop::Exit(exit),
                    })
                };
            }
        }
        let mut dispatch = if KIND == APPLICATION_DISPATCH {
            exit_word.load(Ordering::Relaxed)
        } else {
            0
        };
        let limit = if SINGLE {
            Some(1)
        } else if KIND >= MACHINE_DISPATCH {
            if STEPPED {
                Some(budget)
            } else {
                initial_context.unwrap().1
            }
        } else {
            BOUNDED.then_some(budget)
        };
        let mut steps = 0;
        let mut alias_steps = crate::interp::StepContext::new(budget);
        let model = self.legacy_model.unwrap_or(LegacyCpuModel {
            generation: CpuGeneration::I286,
            model_semantics_id: 0,
        });
        // The model's bus mask, once per call: the dispatch loop's page hint
        // and port-input completion form physical addresses with it.
        let physical_mask = crate::legacy::physical_mask(model.generation);
        let mut context =
            initial_context.map_or_else(crate::lift::legacy::alias_context, |initial| initial.0);
        let direct20 = KIND == super::DIRECT20_DISPATCH;
        let mut direct_bus = direct20
            || KIND == ALIAS_DISPATCH
            || (KIND >= MACHINE_DISPATCH
                && self.legacy_execution.as_ref().unwrap().validated_direct_bus);
        if KIND == MACHINE_DISPATCH {
            // CpuState may have been restored or edited between calls. Sample
            // the opt-in route once, never at each instruction boundary. The
            // twenty-bit and Application dispatchers compile this away.
            let execution = self.legacy_execution.as_mut().unwrap();
            execution.handoff_service = (execution.handoff_service & !HANDOFF_NUMERIC)
                | if self.cpu.numeric_error_route == crate::NumericErrorRoute::External {
                    HANDOFF_NUMERIC
                } else {
                    0
                };
        }
        external_only!($bound, let mut binding_reselected = false;);
        let mut boundary = MachineBoundary::default();
        let mut refresh_boundary = true;
        // Decision-28 stage 3: a handled MMIO transfer of a shared walk can
        // complete inside its block (`device::in_block_access`), and in a
        // compiling run a compiled IN or OUT can (`device::in_block_port`).
        // A run without devices holds an empty slot that has no drop.
        let port_hook = KIND == MACHINE_DISPATCH && DEVICES && ctx.ret_stack != 0;
        // xj-to9.103: and an ordinary Checked walk an IN or OUT
        // (`BlockPass::port`), once one has wanted it (`device::Cpu::checked_ports`),
        // in a run that starts in an unpaged Checked context: a run that
        // starts paged, or Flat32, Segmented or Direct, keeps the hook
        // the other terms ask for, however long after the firmware it runs.
        let checked_ports = KIND == MACHINE_DISPATCH && DEVICES && vm.device_table.has_ports();
        let in_block = super::device::InBlockSlot::<DEVICES>::new(|| {
            (devices.handler.is_some()
                && (vm.device_table.has_mmio()
                    || (port_hook && vm.device_table.has_ports() && self.machine_ports_wanted())
                    || (checked_ports
                        && self.device_cpu().checked_ports
                        && context.segment_class == crate::SegmentClass::Checked
                        && !context.paging_enabled)))
                .then(|| super::device::InBlock::new(vm, self.device_cpu().id))
        });
        let _in_block_scope = in_block.get().map(super::device::InBlock::publish);
        // Interpreted walks complete MMIO transfers in place; a hook made for
        // compiled port accesses alone leaves them on the plain walk.
        let walk_hook = DEVICES && vm.device_table.has_mmio();
        // Stores wholly inside live fields are absorbed where they are made
        // (`live::absorb_at_store`, xj-to9.48).
        let _store_site = if KIND == MACHINE_DISPATCH {
            live::StoreSite::enter(vm)
        } else {
            None
        };
        // Successor links (`links.rs`), for Machine runs of more than one
        // step, after a completed block whose context did not change.
        let linking = KIND >= MACHINE_DISPATCH && !SINGLE && !links::off();
        if linking {
            let execution = self.legacy_execution.as_mut().unwrap();
            execution.links.protected = vm.mem.fetch_policy.is_none();
            execution.on(crate::vm::invalidation::Event::RunBoundary);
        }
        let mut link_from = false;
        macro_rules! machine_exit {
            ($exit:expr) => {{
                let exit = $exit;
                if DEVICES {
                    // Only issued handoffs reach here, after the existing access
                    // and transaction preflight. Seal ownership before completion.
                    if matches!(
                        exit,
                        Exit::PortIo { .. } | Exit::MmioRead { .. } | Exit::MmioWrite { .. }
                    ) && devices.serves(vm, &exit)
                    {
                        let mut run = StepRun {
                            steps,
                            stop: StepStop::Exit(exit),
                        };
                        self.finish_machine_run::<false>(&mut run);
                        let StepStop::Exit(exit) = run.stop else {
                            unreachable!()
                        };
                        let served = devices.access(self, vm, steps, &exit);
                        // A served chunk ran its later elements too, also
                        // when settling its last one failed.
                        steps += std::mem::take(&mut devices.chunk_steps);
                        match served {
                            Some(Ok(())) => {
                                // The run goes on after a handoff that may
                                // have left a walk which had reloaded a data
                                // segment and so reported no context change
                                // (`BlockPass::reloaded`): select again where
                                // the selected identity is no longer the
                                // live state's (xj-to9.59).
                                if !direct20 {
                                    if let Err(exit) = self.reselect_after_handoff(&mut context) {
                                        return DispatchResult::Stepped(StepRun {
                                            steps,
                                            stop: StepStop::Exit(exit),
                                        });
                                    }
                                }
                                direct_bus = direct20 || raw_direct(&self.cpu);
                                refresh_boundary = true;
                                continue;
                            }
                            Some(Err(stop)) => {
                                if matches!(stop, Exit::Device(crate::DeviceStop::Fault { .. })) {
                                    self.device_cpu_mut().fault = Some(stop.clone());
                                }
                                return DispatchResult::Stepped(StepRun {
                                    steps,
                                    stop: StepStop::Exit(stop),
                                });
                            }
                            None => {
                                return DispatchResult::Stepped(StepRun {
                                    steps,
                                    stop: StepStop::Exit(exit),
                                })
                            }
                        }
                    }
                }
                return DispatchResult::Stepped(StepRun {
                    steps,
                    stop: StepStop::Exit(exit),
                });
            }};
        }
        loop {
            if direct20 {
                // spec.md §17.10: the twenty-bit entries have a permanent
                // Direct context, the one every derivation of theirs returns
                // (`legacy_context_for_run`). As a constant it costs no turn.
                context = crate::lift::i8086::CONTEXT;
            }
            if KIND >= MACHINE_DISPATCH {
                let mut linked = std::mem::take(&mut link_from);
                if DEVICES {
                    if self
                        .cpu
                        .port_string_in
                        .as_ref()
                        .is_some_and(|p| p.value.is_some())
                    {
                        if let Err(exit) = self.finish_port_string::<ROUTED, ORDER, SINGLE, KIND>(
                            vm,
                            options,
                            physical_mask,
                            &mut boundary,
                            &mut context,
                            &mut direct_bus,
                        ) {
                            machine_exit!(exit);
                        }
                    }
                    if let Some(exit) = devices.boundary(self, steps) {
                        machine_exit!(exit);
                    }
                    devices.unit_start = crate::DevicePosition {
                        retired_instructions: self.retired,
                        steps,
                    };
                    devices.instruction_ip = self.cpu.rip;
                    devices.code_segment = self.cpu.cs;
                }
                if limit.is_some_and(|limit| steps >= limit) {
                    return DispatchResult::Stepped(StepRun {
                        steps,
                        stop: StepStop::Exit(Exit::BudgetExhausted),
                    });
                }
                external_only!($bound,
                if !binding_reselected && !self.cpu.mmio_retry_active {
                    if let Err(exit) = self.reselect_after_handoff(&mut context) {
                        machine_exit!(exit);
                    }
                    direct_bus = direct20 || raw_direct(&self.cpu);
                    binding_reselected = true;
                }
                );
                // `ctx.ret_stack` holds the compiled TLB view exactly when this
                // run compiles (decision-30 §4), so the loop keeps no flag.
                if KIND == MACHINE_DISPATCH && ctx.ret_stack != 0 && vm.cache.machine_inflight() {
                    // xj-to9.106: a publication drains this turn's code
                    // notices before the drain below, whose drop it records.
                    let before = vm.cache.invalidated_blocks();
                    let published = compiled::drain(vm, exit_word, &self.engine_sections);
                    #[cfg(feature = "test-hooks")]
                    self.churn_ingest();
                    let execution = self.legacy_execution.as_mut().unwrap();
                    if vm.cache.invalidated_blocks() != before {
                        execution.drain_dropped = true;
                        exit_word.fetch_or(crate::memory::DISPATCH_DIRTY, Ordering::Relaxed);
                        #[cfg(any(test, feature = "test-hooks"))]
                        if let Some(census) = execution.machine_jit.smc_census() {
                            census.drops_published += 1;
                        }
                    }
                    execution.machine_jit.counters().compiled += published;
                }
                if refresh_boundary {
                    boundary = self.machine_boundary::<SINGLE, KIND>(options);
                    // xj-to9.79: a stop-when-ready Machine run with IF = 0
                    // runs whole blocks (`lift_stop_one_step`).
                    if KIND == MACHINE_DISPATCH && options.stop_when_irq_ready {
                        self.lift_stop_one_step::<SINGLE>(&mut boundary);
                    }
                    // NEC V20/V30 8080 mode decides its boundary after the
                    // service steps (decision-23 C4a).
                    if direct20 && self.cpu.legacy.reserved & crate::legacy::NEC_EMULATION != 0 {
                        boundary.service = true;
                    }
                }
                // Only an ordinary completed shared block can retain this proof.
                // Helpers, faults and event continuations refresh on the next turn.
                refresh_boundary = true;
                if DEVICES && devices.single_step(self) {
                    boundary.one_step = true;
                }
                let task_pending = boundary.task_pending;
                // A host request, or an NMI edge (spec.md §17.10), in one load.
                // Both are decided out of line, the NMI step included.
                if self.exit_request.word.load(Ordering::Relaxed) & (EXIT_REQUESTED | NMI_EDGE) != 0
                {
                    linked = false;
                    match self.machine_external::<ROUTED, ORDER, SINGLE, KIND>(
                        vm,
                        options,
                        &mut context,
                        task_pending,
                        boundary.pending_io,
                        direct_bus,
                    ) {
                        External::Proceed => {}
                        External::OneStep => {
                            boundary.service = true;
                            boundary.one_step = true;
                            #[cfg(any(test, feature = "test-hooks"))]
                            {
                                boundary.one_step_why |= 8;
                            }
                        }
                        External::Serviced(next, bus) => {
                            boundary = next;
                            direct_bus = bus;
                        }
                        External::Delivered => {
                            // Delivery costs no instruction unit. Re-derive
                            // after the CS reload.
                            context = match self.legacy_context_for_run() {
                                Ok(context) => context,
                                Err(exit) => {
                                    machine_exit!(exit);
                                }
                            };
                            direct_bus = raw_direct(&self.cpu);
                            if self.delivery_stalled() {
                                return DispatchResult::Stepped(StepRun {
                                    steps,
                                    stop: StepStop::Exit(Exit::BudgetExhausted),
                                });
                            }
                            continue;
                        }
                        External::Stop(exit) => {
                            machine_exit!(exit);
                        }
                    }
                }
                if boundary.service {
                    if self.cpu.port_string_in.is_some() {
                        linked = false;
                        if let Err(exit) = self.finish_port_string::<ROUTED, ORDER, SINGLE, KIND>(
                            vm,
                            options,
                            physical_mask,
                            &mut boundary,
                            &mut context,
                            &mut direct_bus,
                        ) {
                            machine_exit!(exit);
                        }
                    }
                    // This is the existing deferred-debug service gate, with
                    // External folded into its flag. Internal with no deferred
                    // debug skips the entire body, including pending-I/O checks.
                    let service = self.legacy_execution.as_ref().unwrap().handoff_service;
                    if !task_pending
                        && service != 0
                        && self.cpu.pending_port_in.is_none()
                        && self.cpu.port_string_in.is_none()
                    {
                        linked = false;
                        if service & HANDOFF_NUMERIC != 0 && !self.machine_pending_io(task_pending)
                        {
                            if let Some(exit) = self.cpu.reconcile_numeric_error(self.cpu.rip) {
                                machine_exit!(exit);
                            }
                        }
                        if service & HANDOFF_DEBUG != 0 {
                            self.queue_debug_event();
                        }
                    }
                    // spec.md §17.10: the NMI step, after an owned
                    // continuation and before a queued IRQ, ran in
                    // `machine_external`.
                    let event = self
                        .legacy_execution
                        .as_ref()
                        .unwrap()
                        .event_retry
                        .or_else(|| {
                            self.pending_irq
                                .filter(|_| {
                                    !task_pending
                                        && self.irq_delivery_ready()
                                        && !self.cpu.mmio_retry_active
                                })
                                .map(|vector| PendingEvent {
                                    irq_consumed: false,
                                    software: false,
                                    after_nmi: false,
                                    source: EventSource::Irq(vector),
                                    ip: self.cpu.rip as u32,
                                    cs: self.cpu.cs,
                                    origin: self.delivery_origin(self.cpu.cs, self.cpu.rip as u32),
                                })
                        });
                    if let Some(event) = event {
                        if let Err(exit) =
                            self.deliver_legacy_event::<ROUTED, ORDER>(vm, context, event)
                        {
                            machine_exit!(exit);
                        }
                        // Delivery costs no instruction unit. Re-derive after the CS reload.
                        context = match self.legacy_context_for_run() {
                            Ok(context) => context,
                            Err(exit) => {
                                machine_exit!(exit);
                            }
                        };
                        direct_bus = raw_direct(&self.cpu);
                        if self.delivery_stalled() {
                            return DispatchResult::Stepped(StepRun {
                                steps,
                                stop: StepStop::Exit(Exit::BudgetExhausted),
                            });
                        }
                        continue;
                    }
                    if options.stop_when_irq_ready
                        && !task_pending
                        && !self.cpu.mmio_retry_active
                        && self.irq_delivery_ready()
                    {
                        return DispatchResult::Stepped(StepRun {
                            steps,
                            stop: StepStop::IrqReady,
                        });
                    }
                    if direct20 && self.cpu.legacy.reserved & crate::legacy::NEC_EMULATION != 0 {
                        // RETEM or CALLN completed as one unit; otherwise stop.
                        if let Err(exit) = self.nec_boundary::<ROUTED, ORDER>(vm) {
                            machine_exit!(exit);
                        }
                        steps += 1;
                        continue;
                    }
                }
                let direct = !task_pending && context.segment_class == crate::SegmentClass::Direct;
                // 8086 Family UM §2.2 p. 2-7: IP is a sixteen-bit offset,
                // including when the embedder has supplied upper storage bits.
                let fetch_offset = if direct20 {
                    self.cpu.rip & 0xffff
                } else {
                    self.cpu.rip
                };
                let linear_fetch = (u64::from(self.cpu.cs) << 4) + fetch_offset;
                let linear_fetch = if direct20 {
                    linear_fetch & 0xfffff
                } else {
                    linear_fetch
                };
                let physical = if direct && direct_bus {
                    linear_fetch
                } else {
                    crate::legacy::physical_span(&self.cpu, physical_mask, linear_fetch, 1).0
                };
                let page = physical >> crate::memory::CODE_PAGE_BITS;
                let dirty = exit_word.load(Ordering::Relaxed) & crate::memory::DISPATCH_DIRTY != 0;
                let dropped = dirty.then(|| vm.cache.invalidated_blocks());
                #[cfg(feature = "test-hooks")]
                if dirty {
                    drain_dispatcher(vm, exit_word);
                } else {
                    vm.handle_smc(exit_word);
                }
                #[cfg(not(feature = "test-hooks"))]
                vm.handle_smc(exit_word);
                // xj-to9.106: a run that compiles keeps the window of each
                // retained Direct page; every other run keeps the hint as it
                // was. A drop a publication drained in such a run
                // (`drain_dropped`) re-raised the notice, so only a turn that
                // drained one reads it.
                let dropped = dropped.is_some_and(|before| {
                    let dispatched = before != vm.cache.invalidated_blocks();
                    if KIND == MACHINE_DISPATCH && ctx.ret_stack != 0 {
                        self.counted_drop(dispatched)
                    } else {
                        dispatched
                    }
                });
                #[cfg(feature = "test-hooks")]
                if dirty {
                    if dropped {
                        crate::churn::diagnostic("demotion", "dispatcher-drop");
                        if KIND != MACHINE_DISPATCH || direct {
                            crate::churn::diagnostic("demotion", "class-or-walk-filtered");
                        } else if ctx.ret_stack == 0 {
                            crate::churn::diagnostic("demotion", "not-a-compiling-turn");
                        }
                    } else {
                        crate::churn::diagnostic("demotion", "noticing-no-drop");
                    }
                }
                if KIND == MACHINE_DISPATCH && dropped && ctx.ret_stack != 0 && !direct {
                    self.note_machine_code_drop(context.paging_enabled, physical_mask);
                }
                let execution = self.legacy_execution.as_mut().unwrap();
                if dropped {
                    if KIND == MACHINE_DISPATCH && ctx.ret_stack != 0 {
                        execution.note_smc_drop(page, self.retired);
                    } else if let Some(last) = execution.last_direct_fetch {
                        // This bounded page hint is only a lowering choice. Precise
                        // source invalidation and byte revalidation remain authoritative.
                        for page in [last >> crate::memory::CODE_PAGE_BITS, page] {
                            if !execution.smc_pages.contains(&page) {
                                if execution.smc_pages.len() == 16 {
                                    execution.smc_pages.remove(0);
                                }
                                execution.smc_pages.push(page);
                            }
                        }
                    }
                }
                // The twenty-bit bus has no masked lowering: only its
                // self-modifying pages are retained.
                // In a run that compiles, a Direct page leaves `smc_pages` a
                // window after its latest code drop (`smc_page_current`).
                let retained = direct
                    && ((!direct20 && !direct_bus)
                        || (execution.smc_pages.contains(&page)
                            && (KIND != MACHINE_DISPATCH
                                || ctx.ret_stack == 0
                                || direct20
                                || execution.smc_page_current(page, self.retired))));
                // Pages that self-modifying code rewrites keep their
                // twenty-bit blocks per vCPU, as the 80286 path's retained
                // pages do. Such a block is invalidated by no store and is
                // checked against its bytes only in `resolve_retained`: a
                // memo or block link that skips resolve must not keep a
                // block resolved while this is set. The successor links
                // refuse every retained twenty-bit page (`links.rs`), this
                // one included.
                let retained20 = direct20 && retained && vm.mem.fetch_policy.is_none();
                // Paged links reconcile their source map before comparing
                // its version. Other paths wait until a turn that drained
                // no code writes before consulting their source generation.
                let mut record = false;
                let followed = if linked && !dirty {
                    let lookup = links::Lookup {
                        context,
                        physical,
                        twenty: direct20,
                        direct,
                        retained,
                        retry: boundary.instruction_retry,
                        paged: KIND == MACHINE_DISPATCH && context.paging_enabled,
                    };
                    let found = execution.follow_link(vm, &self.cpu, lookup);
                    match found {
                        Ok(found) => Some(found),
                        Err(pending) => {
                            record = pending;
                            None
                        }
                    }
                } else {
                    None
                };
                let resolved = external_retry!(
                    $bound,
                    { if !direct20 && boundary.instruction_retry {
                        // As in the ordinary resolver, a retained REP owns one iteration.
                        boundary.one_step = true;
                        execution.instruction_retry.as_ref().map(|retry| (Arc::clone(&retry.ir), retry.walk))
                    } else { None } },
                    { if let Some(found) = followed {
                    Ok(found)
                } else if direct20 {
                    if retained20 {
                        let execution = self.legacy_execution.as_mut().unwrap();
                        super::i8086::resolve_retained(
                            vm,
                            &self.cpu,
                            exit_word,
                            physical,
                            &mut execution.retained20,
                            &mut execution.smc_pages,
                        )
                    } else {
                        super::i8086::resolve(vm, &self.cpu, exit_word, physical)
                    }
                } else if direct && !retained && !boundary.instruction_retry {
                    resolve_direct(vm, self, context, exit_word, physical)
                } else if KIND == MACHINE_DISPATCH && context.paging_enabled {
                    // Keep paged selection behind
                    // the existing Direct source-proof fast path.
                    self.resolve_paged(vm, context)
                } else {
                    // A bus handoff's retry owns only the iteration it
                    // interrupted (decision-16), as the paged string's does
                    // (`execute_paged_string`): the drain at run entry cleared
                    // the notice of a rewrite since, so the next REP iteration
                    // is fetched, not run again from the retained IR. Every
                    // unpaged retry resolves here; the twenty-bit walk keeps
                    // its restart pair (`rep_restart20`).
                    if boundary.instruction_retry {
                        boundary.one_step = true;
                    }
                    let execution = self.legacy_execution.as_mut().unwrap();
                    if execution.context_id == u64::MAX {
                        execution.sync_class(&self.cpu, model, true, crate::SegmentClass::Checked);
                    }
                    execution.resolve::<KIND>(
                        vm,
                        &self.cpu,
                        model,
                        MachineContext {
                            // The masked bus lowering retains the Direct proof;
                            // SMC uses the cheaper original Checked instruction IR.
                            segment_class: if matches!(
                                context.segment_class,
                                crate::SegmentClass::Flat32 | crate::SegmentClass::Segmented
                            ) {
                                context.segment_class
                            } else if direct && !direct_bus {
                                crate::SegmentClass::Direct
                            } else {
                                crate::SegmentClass::Checked
                            },
                            ..context
                        },
                        exit_word,
                    )
                } }
                );
                if record {
                    self.legacy_execution
                        .as_mut()
                        .unwrap()
                        .record_link(vm, &self.cpu, &resolved);
                }
                self.legacy_execution.as_mut().unwrap().last_direct_fetch =
                    (direct && !retained).then_some(linear_fetch);
                probe!(BLOCKS);
                let (mut ir, walk) = match resolved {
                    Ok(ir) => ir,
                    Err(exit) => {
                        self.legacy_execution
                            .as_mut()
                            .unwrap()
                            .direct_proofs
                            .clear();
                        match self.route_legacy_exception::<ROUTED, ORDER>(vm, context, exit) {
                            Ok(()) => {
                                context = match self.legacy_context_for_run() {
                                    Ok(context) => context,
                                    Err(exit) => {
                                        machine_exit!(exit);
                                    }
                                };
                                direct_bus = raw_direct(&self.cpu);
                                if self.delivery_stalled() {
                                    return DispatchResult::Stepped(StepRun {
                                        steps,
                                        stop: StepStop::Exit(Exit::BudgetExhausted),
                                    });
                                }
                                continue;
                            }
                            Err(exit) => {
                                machine_exit!(exit);
                            }
                        }
                    }
                };
                let single_step = boundary.single_step;
                let remaining = if boundary.one_step
                    || (KIND == MACHINE_DISPATCH
                        && boundary.service
                        && (options.stop_when_irq_ready || boundary.irq_pending)
                        && self.stop_when_ready_capped(&ir, walk))
                {
                    1
                } else if DEVICES {
                    devices.cap(
                        self,
                        &ir,
                        steps,
                        limit.map_or(u64::MAX, |limit| limit - steps),
                    )
                } else {
                    limit.map_or(u64::MAX, |limit| limit - steps)
                };
                // Only a run whose handler serves MMIO walks with the Trap-miss
                // hook in its memory provider; every other walk keeps its
                // accesses free of it. The twenty-bit walk is never armed, but
                // takes the same provider in such a run, so the hook's
                // transfer helpers keep one out-of-line copy for both walks.
                let hook = in_block.get();
                // Decision-29: a compiled unit produces the walk's result.
                let compiled = if KIND == MACHINE_DISPATCH && ctx.ret_stack != 0 {
                    // Decision-30 §4: compiled accesses to devices served in
                    // process take the in-block path, armed for this block.
                    // A turn with a transfer or retry open (E5, `pending_io`)
                    // or a queued A20 change (E3) enters no compiled unit, so
                    // the hook is armed without `InBlock::arm`'s own tests.
                    let armed = DEVICES
                        && hook.is_some()
                        && !boundary.pending_io
                        && self
                            .legacy_execution
                            .as_ref()
                            .unwrap()
                            .event_retry
                            .is_none();
                    #[cfg(any(test, feature = "test-hooks"))]
                    let chain_end_before = self.chain_end_before(context);
                    let compiled = if !SINGLE
                        && boundary.one_step
                        && matches!(
                            context.segment_class,
                            crate::SegmentClass::Direct | crate::SegmentClass::Segmented
                        ) {
                        self.held_progress::<ROUTED, ORDER, DEVICES>(
                            vm,
                            &ir,
                            walk,
                            context,
                            remaining,
                            &mut boundary,
                            &mut ctx,
                            exit_word,
                            if armed { hook } else { None },
                            options,
                            devices,
                            steps,
                            limit,
                        )
                    } else {
                        if armed {
                            hook.unwrap().arm_compiled(devices, self, &ir, steps);
                        }
                        self.machine_progress::<ROUTED, ORDER>(
                            vm,
                            &ir,
                            walk,
                            context,
                            remaining,
                            &mut boundary,
                            &mut ctx,
                            exit_word,
                            if armed { hook } else { None },
                        )
                    };
                    // The turn's last block is the one whose exit ended
                    // its chain.
                    #[cfg(any(test, feature = "test-hooks"))]
                    if let Some(before) = chain_end_before {
                        let exiting = match &compiled {
                            Some((_, Some(chain))) => chain.ir.clone(),
                            _ => ir.clone(),
                        };
                        self.chain_end_after(before, context, &exiting);
                    }
                    if armed {
                        hook.unwrap().disarm();
                    }
                    match compiled {
                        // Decision-31 §2.3: a chain charges its completed
                        // blocks first; the turn then goes on as for the
                        // last block alone.
                        Some((compiled, Some(chain))) => {
                            steps += chain.prefix;
                            self.retired += chain.prefix;
                            self.executed += chain.prefix;
                            ir = chain.ir;
                            Some(compiled)
                        }
                        Some((compiled, None)) => Some(compiled),
                        None => None,
                    }
                } else {
                    None
                };
                // Decision-30 §6: a compiled block that completed its
                // instructions with the default outcome takes the fast arm.
                // It armed no shadow and left no retry (E3-E5). A held entry
                // consumes inhibition and refreshes the next boundary.
                // It took no software interrupt, so the delivery log has
                // nothing to record (`MachineBoundary::compiled_epilogue`).
                let compiled = match compiled {
                    Some(compiled::Compiled::Done { count, stop })
                        if !boundary.compiled_epilogue =>
                    {
                        if DEVICES {
                            devices.unit_start = crate::DevicePosition {
                                retired_instructions: self.retired + count,
                                steps: steps + count,
                            };
                            devices.instruction_ip = self.cpu.rip;
                            devices.code_segment = self.cpu.cs;
                        }
                        steps += count;
                        self.retired += count;
                        self.executed += count;
                        self.sti_shadow = false;
                        self.ss_shadow = 0;
                        refresh_boundary = options.stop_when_irq_ready;
                        link_from =
                            linking && (ir.link_exit || matches!(walk, BlockWalk::Paged)) && !stop;
                        #[cfg(test)]
                        self.note_link_exit(&ir);
                        continue;
                    }
                    Some(compiled::Compiled::Done { count, stop }) => {
                        Some((compiled::completed(count), stop))
                    }
                    Some(compiled::Compiled::Walk(progress)) => Some((progress, false)),
                    None => None,
                };
                let compiled_stop = compiled.as_ref().is_some_and(|(_, stop)| *stop);
                #[cfg(any(test, feature = "test-hooks"))]
                let census = compiled.is_none() && KIND == MACHINE_DISPATCH && ctx.ret_stack != 0;
                let progress = if let Some((progress, _)) = compiled {
                    progress
                } else if direct20 {
                    macro_rules! execute_shared20 {
                        ($device:literal) => {
                            crate::interp::legacy::execute_shared20::<ROUTED, ORDER, $device, $bound>(
                                &ir,
                                &mut self.cpu,
                                &vm.mem,
                                &mut self.interp_scratch,
                                remaining,
                                exit_word,
                                self.sti_shadow,
                                self.ss_shadow,
                                boundary.irq_pending,
                                // A twenty-bit model is never blocked (`nmi.rs`).
                                false,
                            )
                        };
                    }
                    if hook.is_some() {
                        execute_shared20!(true)
                    } else {
                        execute_shared20!(false)
                    }
                } else if KIND >= MACHINE_DISPATCH
                    && matches!(walk, BlockWalk::Protected | BlockWalk::Paged)
                {
                    if context.paging_enabled {
                        self.execute_paged::<ROUTED, ORDER, $bound>(
                            vm,
                            &ir,
                            context,
                            remaining,
                            matches!(walk, BlockWalk::Paged),
                        )
                    } else {
                        self.legacy_execution
                            .as_mut()
                            .unwrap()
                            .execute_protected_block::<ROUTED, ORDER, $bound>(
                                &ir,
                                &mut self.cpu,
                                &vm.mem,
                                &mut self.interp_scratch,
                                model,
                                self.retired,
                            )
                    }
                } else {
                    // The shared walk's memory provider and the unpaged block
                    // pass (`BlockWalk::Direct`) complete a handled transfer
                    // in place, unpaged (the handoff names no linear address).
                    // Neither is armed with an event continuation open (here)
                    // or an A20 change queued (`InBlock::arm`), each also
                    // asserted never to be met.
                    // An owned continuation is delivered at the boundary
                    // before any walk. A queued A20 change exists only while
                    // memory is in flight (`Vcpu::set_a20_enabled`) and is
                    // applied where the walk that finishes it completes; the
                    // retry state the hook refuses (`InBlock::arm`) is what
                    // keeps it queued there. Were one queued here, a handoff
                    // with no retry open would apply it before re-executing,
                    // which a walk going on would not.
                    // xj-to9.103: an ordinary Checked walk completes port
                    // transfers in place as well (`BlockPass::port`).
                    let checked_walk = checked_ports
                        && matches!(walk, BlockWalk::Direct)
                        && ir
                            .legacy_context
                            .is_some_and(|c| c.segment_class == crate::SegmentClass::Checked);
                    let hook = hook.filter(|_| walk_hook || checked_walk);
                    if DEVICES && matches!(walk, BlockWalk::Shared | BlockWalk::Direct) {
                        if let Some(hook) = hook {
                            let execution = self.legacy_execution.as_ref().unwrap();
                            debug_assert!(execution.event_retry.is_none());
                            if execution.event_retry.is_none() && !context.paging_enabled {
                                hook.arm(devices, self, &ir, steps);
                            }
                        }
                    }
                    macro_rules! execute_block {
                        ($device:literal) => {{
                            let execution = self.legacy_execution.as_mut().unwrap();
                            crate::interp::legacy::execute_block::<ROUTED, ORDER, $device, $bound>(
                                walk,
                                &ir,
                                &mut self.cpu,
                                &vm.mem,
                                &mut self.interp_scratch,
                                remaining,
                                exit_word,
                                &mut execution.task_switch,
                                self.sti_shadow,
                                self.ss_shadow,
                                boundary.irq_pending,
                                self.nmi_state & NMI_BLOCKED != 0,
                            )
                        }};
                    }
                    if let Some(hook) = hook {
                        let progress = execute_block!(true);
                        hook.disarm();
                        progress
                    } else {
                        execute_block!(false)
                    }
                };
                #[cfg(any(test, feature = "test-hooks"))]
                if census {
                    self.census_retired(progress.retired);
                }
                if DEVICES {
                    let port = progress.outcome.as_ref().is_some_and(|o| {
                        o.as_ref()
                            .is_ok_and(|o| matches!(o.exit, Some(Exit::PortIo { .. })))
                    });
                    // Port operations terminate their IR block, but in an
                    // unpaged Checked block, whose IN or OUT can end a walk
                    // before its last instruction (xj-to9.103,
                    // `checked_port_ip`). INS holds its IP until the store; a
                    // non-final OUTS element also holds it.
                    let checked_port = port
                        && ir.icount > 1
                        && ir.legacy_context.is_some_and(|c| {
                            c.segment_class == crate::SegmentClass::Checked && !c.paging_enabled
                        });
                    if checked_port && checked_ports && in_block.get().is_none() {
                        self.device_cpu_mut().checked_ports = true;
                    }
                    let port_ip = if checked_port {
                        checked_port_ip(&ir, self.cpu.rip)
                    } else if port {
                        ir.ops
                            .iter()
                            .rev()
                            .find_map(|op| match op {
                                IrOp::InsnStart { guest_addr } => Some(*guest_addr),
                                _ => None,
                            })
                            .unwrap_or(ir.guest_start)
                    } else {
                        self.cpu.rip
                    };
                    let final_retired = port
                        && self
                            .cpu
                            .port_string_in
                            .as_ref()
                            .map_or(self.cpu.rip != port_ip, |p| p.next_ip != p.rip);
                    devices.unit_start = crate::DevicePosition {
                        retired_instructions: self.retired + progress.retired
                            - u64::from(final_retired),
                        steps: steps + progress.steps - u64::from(port),
                    };
                    devices.instruction_ip = port_ip;
                    devices.code_segment = self.cpu.cs;
                    // Decision-36: a REP INS or OUTS element may start a
                    // chunk where the boundaries after its elements would
                    // deliver and stop nothing but on the step budget.
                    if port
                        && !boundary.one_step
                        && !boundary.task_pending
                        && self.pending_irq.is_none()
                        && self.legacy_execution.as_ref().is_some_and(|e| {
                            e.event_retry.is_none()
                                && e.handoff_service & HANDOFF_DEBUG == 0
                                && e.pending_a20_enabled.is_none()
                        })
                        && self.exit_request.word.load(Ordering::Relaxed)
                            & (EXIT_REQUESTED | NMI_EDGE)
                            == 0
                    {
                        let room = limit.map_or(u64::MAX, |limit| {
                            (limit + 1).saturating_sub(steps + progress.steps)
                        });
                        devices.string = port_strings::site(&ir, port_ip, context, room);
                    }
                }
                if direct20 {
                    self.cpu.rip &= 0xffff;
                    // A string is its block's only instruction (`i8086::lift_block`
                    // ends the block before and after one), so a longer block, or
                    // one left at another IP, holds no pair: no scan of its ops.
                    let restart = if ir.icount == 1 && self.cpu.rip == ir.guest_start {
                        ir.ops.iter().find_map(|op| match op {
                            IrOp::Legacy(crate::legacy::LegacyOp::WrappedString {
                                restart_ip,
                                rep,
                                ..
                            }) if !matches!(rep, crate::ir::RepKind::None) => {
                                Some((self.cpu.cs, self.cpu.rip as u16, *restart_ip))
                            }
                            _ => None,
                        })
                    } else {
                        None
                    };
                    // UM §2.7 p. 2-42: only a string with a completed element is
                    // interrupted inside the instruction. A stop before its first
                    // element keeps the full owner unless an earlier walk already
                    // completed one (the same pair is still pending; a host edit
                    // of the string or its inputs dropped it at entry, xj-50w.15).
                    let execution = self.legacy_execution.as_mut().unwrap();
                    execution.rep_restart20 = restart.filter(|pair| {
                        progress.steps != 0 || execution.rep_restart20 == Some(*pair)
                    });
                }
                if !single_step && progress.outcome.is_none() {
                    steps += progress.steps;
                    self.retired += progress.retired;
                    self.executed += progress.retired;
                    self.sti_shadow = progress.sti_shadow;
                    self.ss_shadow = progress.ss_shadow;
                    if boundary.instruction_retry {
                        self.legacy_execution.as_mut().unwrap().instruction_retry = None;
                        boundary.instruction_retry = false;
                    }
                    // 8086 Family UM §2.6 p. 2-28: a lifted POPF or IRET can load
                    // TF; the instruction after it is the first one trapped.
                    refresh_boundary = boundary.one_step
                        || (KIND == MACHINE_DISPATCH && options.stop_when_irq_ready)
                        || boundary.pending_io
                        || self.sti_shadow
                        || self.ss_shadow & SS_HOLD != 0
                        || (direct20 && self.cpu.rflags_system & 0x100 != 0);
                    link_from = linking && (ir.link_exit || matches!(walk, BlockWalk::Paged));
                    #[cfg(test)]
                    self.note_link_exit(&ir);
                    if boundary.cold_epilogue {
                        if self.delivery_log.is_some() {
                            self.record_unit(direct20, &ir, &progress);
                        }
                        // A queued A20 change, or an IRET that ends NMI
                        // blocking: derive the bus and the boundary again.
                        if self.machine_epilogue(&ir, progress.retired) {
                            direct_bus = raw_direct(&self.cpu);
                            refresh_boundary = true;
                            link_from = false;
                        }
                    }
                    if SINGLE && steps != 0 && !(DEVICES && context.paging_enabled) {
                        // A spent one-step budget: the next turn's budget
                        // test returns this, before anything else runs.
                        return DispatchResult::Stepped(StepRun {
                            steps,
                            stop: StepStop::Exit(Exit::BudgetExhausted),
                        });
                    }
                    continue;
                }
                steps += progress.steps;
                self.retired += progress.retired;
                self.executed += progress.retired;
                // spec.md §17.10: while NMI is blocked, an IRET this unit
                // retired, or one that faulted, ends blocking. Blocking sets
                // `cold_epilogue`, as for the fast arm; a twenty-bit model is
                // never blocked (`nmi.rs`).
                if boundary.cold_epilogue {
                    if !direct20 {
                        self.nmi_after_progress(&ir, &progress);
                    }
                    if self.delivery_log.is_some() {
                        self.record_unit(direct20, &ir, &progress);
                    }
                }
                let failed_sti = progress.sti_shadow;
                let outcome = progress.into_outcome();
                if !outcome.as_ref().is_ok_and(|outcome| {
                    !outcome.context_changed && !outcome.translations_invalidated
                }) {
                    self.legacy_execution
                        .as_mut()
                        .unwrap()
                        .direct_proofs
                        .clear();
                }
                // NEC V20/V30: BRKEM or RETI made MD 0. Both refuse a start
                // with BRK = 1 before they commit (interp/i8086.rs), so no
                // single-step boundary reaches this point.
                if direct20 && self.cpu.legacy.reserved & crate::legacy::NEC_EMULATION != 0 {
                    debug_assert!(!single_step);
                    let brkem = ir.ops.iter().rev().find_map(|op| match op {
                        IrOp::Legacy(crate::legacy::LegacyOp::Brkem20 { vector, .. }) => {
                            Some(*vector)
                        }
                        _ => None,
                    });
                    self.legacy_execution.as_mut().unwrap().nec_entry = Some(match brkem {
                        Some(vector) => crate::I8080Entry::Brkem { vector },
                        None => crate::I8080Entry::Reti,
                    });
                }
                match outcome {
                    Ok(outcome) => {
                        // Decision-16 §4: the SS class is not rearmed; the NMI
                        // hold is, by every load (spec.md §17.10).
                        let arm_ss = outcome.arm_ss & SS_HOLD != 0 && self.ss_shadow & SS_HOLD == 0;
                        if self.cpu.port_string_in.is_none() {
                            self.sti_shadow = outcome.arm_sti;
                            self.ss_shadow = u8::from(arm_ss) | (outcome.arm_ss & NMI_HOLD);
                        }
                        if self.cpu.mmio_retry_active {
                            self.cpu.finish_mmio_retry(None);
                        }
                        // SDM Vol 2B REP, p. 4-564: a completed iteration is an
                        // interruption window with updated registers (decision-22).
                        self.legacy_execution.as_mut().unwrap().instruction_retry = None;
                        // The protected walks report every completion here; an
                        // ordinary one links its successor as the fast arm does.
                        link_from = linking
                            && (ir.link_exit
                                || (KIND == MACHINE_DISPATCH && context.paging_enabled))
                            && outcome.exit.is_none()
                            && !outcome.context_changed
                            && !single_step
                            && !compiled_stop;
                        #[cfg(test)]
                        self.note_link_exit(&ir);
                        if self
                            .legacy_execution
                            .as_ref()
                            .unwrap()
                            .pending_a20_enabled
                            .is_some()
                        {
                            link_from = false;
                            if let Err(exit) =
                                self.apply_pending_a20_in_run(&mut context, &mut direct_bus)
                            {
                                machine_exit!(exit);
                            }
                        }
                        if !direct20 && outcome.context_changed {
                            probe!(RESELECTIONS);
                            let execution = self.legacy_execution.as_mut().unwrap();
                            if outcome.translations_invalidated {
                                #[cfg(feature = "test-hooks")]
                                diag::note_context(diag::ContextNote::Invalidated);
                                execution.on(crate::vm::invalidation::Event::Cr3Load);
                            }
                            if self.cpu.legacy.cr0 & (1 << 31) != 0 {
                                context = match self.reselect_paged_context() {
                                    Ok(context) => context,
                                    Err(exit) => {
                                        machine_exit!(exit);
                                    }
                                };
                            } else {
                                if context.paging_enabled {
                                    self.legacy_execution
                                        .as_mut()
                                        .unwrap()
                                        .forget_paged_selection();
                                }
                                context = match self.legacy_context_for_run() {
                                    Ok(context) => context,
                                    Err(exit) => {
                                        machine_exit!(exit);
                                    }
                                };
                                self.legacy_execution.as_mut().unwrap().sync_class(
                                    &self.cpu,
                                    model,
                                    true,
                                    context.segment_class,
                                );
                            }
                            direct_bus = raw_direct(&self.cpu);
                        }
                        // I286 PRM Appendix B MOV p. B-73, POP p. B-83;
                        // 80386 PRM §9.2.4 pp. 9-3–4, §17 MOV p. 17-109,
                        // POP p. 17-126: only MOV/POP SS suppress this boundary.
                        // SDM Vol 3A §7.8.3 pp. 7-8–9: consecutive SS loads
                        // guarantee inhibition only for the first load; LSS has none.
                        let debug = single_step && !arm_ss && !outcome.suppress_debug;
                        if debug {
                            if matches!(
                                outcome.exit,
                                Some(
                                    Exit::PortIo { .. }
                                        | Exit::ExternalNumericError {
                                            event: crate::NumericErrorEvent::Asserted,
                                            ..
                                        }
                                )
                            ) {
                                self.legacy_execution.as_mut().unwrap().handoff_service |=
                                    HANDOFF_DEBUG;
                            } else {
                                context =
                                    match self.deliver_step_trap::<ROUTED, ORDER, KIND>(vm, &ir) {
                                        Ok(context) => context,
                                        Err(exit) => {
                                            machine_exit!(exit);
                                        }
                                    };
                                direct_bus = raw_direct(&self.cpu);
                                // HLT completed; the enabled debug trap resumes at
                                // its successor (I286 PRM Appendix B p. B-42;
                                // 80386 PRM §17 HLT p. 17-60).
                                continue;
                            }
                        }
                        if let Some(exit) = outcome.exit {
                            machine_exit!(exit);
                        }
                    }
                    Err(exit) => {
                        // A Direct flag singleton can arm STI before the Shared
                        // walk fails. Preserve that walk's reported STI state.
                        if KIND == MACHINE_DISPATCH
                            && matches!(walk, BlockWalk::Shared)
                            && context.segment_class == crate::SegmentClass::Direct
                            && context.generation == CpuGeneration::I386
                        {
                            self.sti_shadow = failed_sti;
                        }
                        // An architectural fault abandons this attempt before it is
                        // returned to the embedder; only resumable transfers keep IR.
                        self.cpu.finish_mmio_retry(Some(&exit));
                        if self.cpu.mmio_retry_active
                            || self
                                .legacy_execution
                                .as_ref()
                                .unwrap()
                                .task_switch
                                .context()
                                .is_some()
                        {
                            // A task-switch handoff may already own the incoming
                            // IP. Its original singleton must keep that ownership.
                            let retry = if ir.icount > 1
                                && (direct
                                    || context.regime == MachineRegime::Virtual8086
                                    || matches!(
                                        context.segment_class,
                                        crate::SegmentClass::Flat32
                                            | crate::SegmentClass::Segmented
                                            | crate::SegmentClass::Checked
                                    )) {
                                self.legacy_execution
                                    .as_mut()
                                    .unwrap()
                                    .retry_slice(&ir, self.cpu.rip)
                            } else {
                                ir
                            };
                            self.legacy_execution.as_mut().unwrap().instruction_retry =
                                Some(InstructionRetry {
                                    stamp: LegacyContextStamp::new(&self.cpu, model),
                                    ip: self.cpu.rip,
                                    mxcsr_mode: self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK,
                                    walk: if context.paging_enabled {
                                        BlockWalk::Protected
                                    } else if matches!(
                                        context.segment_class,
                                        crate::SegmentClass::Flat32
                                            | crate::SegmentClass::Segmented
                                    ) {
                                        BlockWalk::for_flat32(&retry)
                                    } else if direct {
                                        BlockWalk::for_ir::<false>(&retry)
                                    } else {
                                        walk
                                    },
                                    ir: retry,
                                });
                        } else {
                            self.legacy_execution.as_mut().unwrap().instruction_retry = None;
                            if self
                                .legacy_execution
                                .as_ref()
                                .unwrap()
                                .pending_a20_enabled
                                .is_some()
                            {
                                self.apply_pending_a20();
                            }
                        }
                        if matches!(exit, Exit::Exception { .. }) {
                            let fault_context = if self
                                .legacy_execution
                                .as_ref()
                                .unwrap()
                                .task_switch
                                .committed
                            {
                                crate::interp::legacy::tasks::fault_context(
                                    &self.cpu,
                                    context.generation,
                                )
                            } else {
                                context
                            };
                            match self.route_legacy_exception::<ROUTED, ORDER>(
                                vm,
                                fault_context,
                                exit,
                            ) {
                                Ok(()) => {
                                    context = match self.legacy_context_for_run() {
                                        Ok(context) => context,
                                        Err(exit) => {
                                            machine_exit!(exit);
                                        }
                                    };
                                    direct_bus = raw_direct(&self.cpu);
                                    if self.delivery_stalled() {
                                        return DispatchResult::Stepped(StepRun {
                                            steps,
                                            stop: StepStop::Exit(Exit::BudgetExhausted),
                                        });
                                    }
                                    continue;
                                }
                                Err(exit) => {
                                    machine_exit!(exit);
                                }
                            }
                        }
                        machine_exit!(exit);
                    }
                }
            } else if KIND == ALIAS_DISPATCH {
                let pending = self.cpu.mmio_retry_active
                    || self.cpu.pending_mmio.is_some()
                    || self.cpu.pending_mmio_write
                    || self.cpu.pending_port_in.is_some();
                if STEPPED && alias_steps.remaining == 0 {
                    return DispatchResult::Stepped(StepRun {
                        steps,
                        stop: StepStop::Exit(Exit::BudgetExhausted),
                    });
                }
                if !pending && exit_word.load(Ordering::Relaxed) & EXIT_REQUESTED != 0 {
                    return DispatchResult::Stepped(StepRun {
                        steps,
                        stop: StepStop::Exit(
                            self.interrupted(crate::FaultPath::Interpreter, false),
                        ),
                    });
                }
                if let Some(exit) = self.alias_code_space_exit(vm) {
                    return DispatchResult::Stepped(StepRun {
                        steps,
                        stop: StepStop::Exit(exit),
                    });
                }
                if !STEPPED && BOUNDED && steps >= budget {
                    return DispatchResult::Stepped(StepRun {
                        steps,
                        stop: StepStop::Exit(Exit::BudgetExhausted),
                    });
                }
                vm.handle_smc(exit_word);
                external_only!($bound,
                    let retry_ir = self.alias_retry();
                    let retrying = retry_ir.is_some();
                );
                if external_value!($bound,
                    !STEPPED && self.cpu.mmio_retry_active && !retrying,
                    !STEPPED && self.cpu.mmio_retry_active
                ) {
                    let mut info = crate::interp::RetireInfo {
                        consistency: vm.consistency,
                        sti_shadow: self.sti_shadow,
                        ss_shadow: self.ss_shadow & SS_HOLD != 0,
                        exit_request: Some(exit_word),
                        ..Default::default()
                    };
                    let ip = self.cpu.rip;
                    let result = crate::interp::step_one_mode::<ROUTED, $bound>(
                        &vm.mem,
                        &mut self.cpu,
                        self.mode,
                        &mut self.interp_scratch,
                        &mut info,
                    );
                    self.retired += info.retired;
                    self.sti_shadow = info.sti_shadow;
                    self.ss_shadow = u8::from(info.ss_shadow);
                    match result {
                        StepResult::Continue => {
                            if BOUNDED {
                                steps += 1;
                            }
                            continue;
                        }
                        StepResult::Exit(Exit::Syscall) => {
                            return DispatchResult::Stepped(StepRun {
                                steps,
                                stop: StepStop::Exit(
                                    self.syscall(crate::FaultPath::Interpreter, ip),
                                ),
                            })
                        }
                        StepResult::Exit(Exit::Interrupted) => {
                            return DispatchResult::Stepped(StepRun {
                                steps,
                                stop: StepStop::Exit(self.interrupted(
                                    crate::FaultPath::Helper {
                                        family: crate::FaultHelper::String,
                                        caller: crate::HelperCaller::Interpreter,
                                    },
                                    false,
                                )),
                            })
                        }
                        StepResult::Exit(exit) => {
                            return DispatchResult::Stepped(StepRun {
                                steps,
                                stop: StepStop::Exit(exit),
                            })
                        }
                    }
                }
                if self.pending_irq.is_some() && self.irq_ready() {
                    let vector = self.pending_irq.take().unwrap();
                    let ip = self.cpu.rip;
                    match crate::interp::deliver_interrupt(
                        &mut self.cpu,
                        &vm.mem,
                        ip,
                        vector,
                        ip,
                        vm.consistency,
                    )
                    .into_step()
                    {
                        StepResult::Continue => {
                            self.sti_shadow = false;
                            self.ss_shadow = 0;
                            if !STEPPED && BOUNDED {
                                steps += 1;
                            }
                            continue;
                        }
                        StepResult::Exit(exit) => {
                            return DispatchResult::Stepped(StepRun {
                                steps,
                                stop: StepStop::Exit(exit),
                            })
                        }
                    }
                }
                if STOP && self.irq_ready() {
                    return DispatchResult::Stepped(StepRun {
                        steps,
                        stop: StepStop::IrqReady,
                    });
                }
                if !STEPPED && vm.time_enabled {
                    self.record_shared_resolve(shared_reason, self.cpu.rip);
                }
                let fetch = FetchAddr::for_mode(CpuMode::Real16, self.cpu.rip, self.cpu.cs);
                let ir = match external_retry!(
                    $bound,
                    retry_ir,
                    resolve_alias::<STEPPED>(
                        vm,
                        &mut self.time_dispatch,
                        exit_word,
                        &self.engine_sections,
                        fetch,
                        self.cpu.mxcsr,
                    )
                ) {
                    Ok(ir) => ir,
                    Err(exit) if crate::x87::emulated_esc(&self.cpu, self.mode, &exit) => {
                        match self.step_instruction(vm) {
                            StepResult::Continue => {
                                if !STEPPED && BOUNDED {
                                    steps += 1;
                                }
                                continue;
                            }
                            StepResult::Exit(exit) => {
                                return DispatchResult::Stepped(StepRun {
                                    steps,
                                    stop: StepStop::Exit(exit),
                                })
                            }
                        }
                    }
                    Err(exit) => {
                        return DispatchResult::Stepped(StepRun {
                            steps,
                            stop: StepStop::Exit(exit),
                        })
                    }
                };

                if !STEPPED && vm.time_enabled {
                    shared_reason = SharedReason::Interpreter;
                    crate::time_stats::interpreted();
                }
                let mut info = crate::interp::RetireInfo {
                    code_base: u64::from(self.cpu.cs) << 4,
                    consistency: vm.consistency,
                    sti_shadow: self.sti_shadow,
                    ss_shadow: self.ss_shadow & SS_HOLD != 0,
                    exit_request: Some(exit_word),
                    trace: vm.lockstep_trace.as_deref(),
                    ..Default::default()
                };
                alias_steps.pending_irq = self.pending_irq.is_some();
                let result = if STEPPED {
                    if self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK == 0 {
                        crate::interp::interpret_block_steps::<ROUTED, true, STOP, $bound>(
                            &ir,
                            &mut self.cpu,
                            &vm.mem,
                            &mut self.interp_scratch,
                            &mut info,
                            &mut alias_steps,
                        )
                    } else {
                        crate::interp::interpret_block_steps::<ROUTED, false, STOP, $bound>(
                            &ir,
                            &mut self.cpu,
                            &vm.mem,
                            &mut self.interp_scratch,
                            &mut info,
                            &mut alias_steps,
                        )
                    }
                } else if self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK == 0 {
                    crate::interp::interpret_block_fp::<ROUTED, true, $bound>(
                        &ir,
                        &mut self.cpu,
                        &vm.mem,
                        &mut self.interp_scratch,
                        &mut info,
                    )
                } else {
                    crate::interp::interpret_block_fp::<ROUTED, false, $bound>(
                        &ir,
                        &mut self.cpu,
                        &vm.mem,
                        &mut self.interp_scratch,
                        &mut info,
                    )
                };
                self.retired += info.retired;
                self.executed += info.retired;
                self.sti_shadow = info.sti_shadow;
                self.ss_shadow = u8::from(info.ss_shadow);
                steps = if STEPPED {
                    alias_steps.steps
                } else {
                    steps + 1
                };
                external_only!($bound,
                    if info.retired != 0 {
                        self.clear_alias_retry();
                    }
                    if !STEPPED && retrying {
                        if let crate::interp::BlockResult::Exit(
                            exit @ crate::interp::InterpExit::DetailedException { .. }
                        ) = result {
                            // Unstepped replay keeps step_one's fault handoff.
                            return DispatchResult::Stepped(StepRun {
                                steps,
                                stop: StepStop::Exit(exit.into_exit()),
                            });
                        }
                    }
                );
                match result {
                    crate::interp::BlockResult::Continue
                    | crate::interp::BlockResult::ModeChange => continue,
                    crate::interp::BlockResult::Exit(exit @ (
                        crate::interp::InterpExit::MmioRead { .. }
                        | crate::interp::InterpExit::MmioWrite { .. }
                    )) => return Self::alias_mmio_exit(
                        &mut self.legacy_execution, &self.cpu, Arc::clone(&ir), steps, exit
                    ),
                    crate::interp::BlockResult::Exit(exit) => match exit.into_exit() {
                        Exit::Syscall => {
                            return DispatchResult::Stepped(StepRun {
                                steps,
                                stop: StepStop::Exit(self.syscall_interpreted(&ir)),
                            })
                        }
                        Exit::Interrupted => {
                            let path = if !STEPPED || alias_steps.string_interrupted {
                                crate::FaultPath::Helper {
                                    family: crate::FaultHelper::String,
                                    caller: crate::HelperCaller::Interpreter,
                                }
                            } else {
                                crate::FaultPath::Interpreter
                            };
                            return DispatchResult::Stepped(StepRun {
                                steps,
                                stop: StepStop::Exit(self.interrupted(path, false)),
                            });
                        }
                        Exit::Exception { addr, vector, .. } => {
                            match crate::interp::deliver_interrupt(
                                &mut self.cpu,
                                &vm.mem,
                                addr,
                                vector,
                                addr,
                                vm.consistency,
                            )
                            .into_step()
                            {
                                StepResult::Continue => {
                                    self.sti_shadow = false;
                                    self.ss_shadow = 0;
                                    continue;
                                }
                                StepResult::Exit(exit) => {
                                    return DispatchResult::Stepped(StepRun {
                                        steps,
                                        stop: StepStop::Exit(exit),
                                    })
                                }
                            }
                        }
                        exit @ Exit::UnmappedMemory { .. } => {
                            let split = self.split_alias::<ROUTED, STEPPED, STOP, $bound>(
                                vm,
                                &ir,
                                exit,
                                exit_word,
                                &mut alias_steps,
                            );
                            if STEPPED {
                                steps = alias_steps.steps;
                            }
                            match split {
                                None => continue,
                                Some(stop) => {
                                    return DispatchResult::Stepped(StepRun { steps, stop })
                                }
                            }
                        }
                        exit => {
                            return DispatchResult::Stepped(StepRun {
                                steps,
                                stop: StepStop::Exit(exit),
                            })
                        }
                    },
                }
            } else {
                // The outer dispatcher may invalidate code or invoke backend callbacks.
                // Retain guest control only in the integer-only compiled chain below.
                if !DEFAULT {
                    fp_mode.default();
                }
                if dispatch & EXIT_REQUESTED != 0
                    && self.cpu.pending_mmio.is_none()
                    && !self.cpu.pending_mmio_write
                    && self.cpu.pending_port_in.is_none()
                    && self.cpu.port_string_in.is_none()
                {
                    return DispatchResult::Application(Ok(Exit::Interrupted));
                }
                if dispatch & CODE_SPACE_EXHAUSTED != 0 {
                    self.clear_code_space_notification(vm, exit_word);
                }
                if let Some(exit) = self.code_space_exit(vm) {
                    return DispatchResult::Application(Ok(exit));
                }
                if BOUNDED && blocks_run >= budget {
                    return DispatchResult::Application(Ok(Exit::BudgetExhausted));
                }

                // SMC (§10): drop any cached block a prior block's store landed on,
                // before fetching the next one, so re-execution re-lifts fresh bytes.
                vm.handle_smc(exit_word);

                // Participation precedes resolving or probing any executable pointer.
                // Its scope includes cold fault decoding and every chain transfer;
                // continue/return/unwind all announce quiescence through RAII.
                let execution = participant.as_mut().unwrap().enter();

                // Flush the fast-resolve cache if any invalidation happened since we
                // last synced — covers same-thread SMC (just handled above) and
                // cross-thread SMC (another vcpu bumped the epoch). Ordered after
                // `handle_smc` so a probe never predates its own invalidation.
                let epoch = self.fast_lifetime.epoch();
                if epoch != self.fast_epoch {
                    self.fast_clear();
                    self.fast_epoch = epoch;
                    self.fast_empty_reason = PrivateMiss::Epoch;
                }

                // Resume after an MMIO trap the JIT deferred (§5.2): once the
                // embedder has supplied the read value (`complete_mmio_read`) or
                // acknowledged the write (`complete_mmio_write`), single-step the
                // faulting instruction on the interpreter — it consumes the pending
                // value/ack and advances RIP — before dispatching the next block. (Under
                // the interpreter backend this is equivalent to re-dispatching the block;
                // it just does the one faulting instruction first.)
                // A RAM fault may have consumed the pending completion while leaving
                // recorded transfers. Keep that retry on the interpreter until completion;
                // compiled blocks never inherit answers from a partially serviced operand.
                if self.cpu.mmio_retry_active {
                    if !DEFAULT {
                        fp_mode.default();
                    }
                    // Finish the pending transfer before honouring a host request at
                    // an instruction or REP element boundary (SDM Vol 2B §4.3,
                    // REP Description/Operation, pp. 4-563–4-564).
                    let mut info = crate::interp::RetireInfo {
                        consistency: vm.consistency,
                        sti_shadow: self.sti_shadow,
                        ss_shadow: self.ss_shadow & SS_HOLD != 0,
                        exit_request: Some(exit_word),
                        ..Default::default()
                    };
                    let instruction_rip = self.cpu.rip;
                    let r = crate::interp::step_one_mode::<ROUTED, $bound>(
                        &vm.mem,
                        &mut self.cpu,
                        self.mode,
                        &mut self.interp_scratch,
                        &mut info,
                    );
                    self.retired += info.retired;
                    self.sti_shadow = info.sti_shadow;
                    self.ss_shadow = u8::from(info.ss_shadow);
                    match r {
                        StepResult::Continue => {
                            if BOUNDED {
                                blocks_run += 1;
                            }
                            if self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK != mxcsr_mode {
                                return DispatchResult::Application(Err(blocks_run));
                            }
                            dispatch = exit_word.load(Ordering::Relaxed);
                            if dispatch & EXIT_REQUESTED != 0 {
                                return DispatchResult::Application(Ok(
                                    self.interrupted(crate::FaultPath::Interpreter, false)
                                ));
                            }
                            continue;
                        }
                        StepResult::Exit(Exit::Syscall) => {
                            return DispatchResult::Application(Ok(
                                self.syscall(crate::FaultPath::Interpreter, instruction_rip)
                            ));
                        }
                        StepResult::Exit(Exit::Interrupted) => {
                            return DispatchResult::Application(Ok(self.interrupted(
                                crate::FaultPath::Helper {
                                    family: crate::FaultHelper::String,
                                    caller: crate::HelperCaller::Interpreter,
                                },
                                false,
                            )));
                        }
                        StepResult::Exit(exit) => {
                            return DispatchResult::Application(Ok(crate::fault::qualify_real16(
                                exit, &self.cpu,
                            )))
                        }
                    }
                }

                // Application Long64/Compat32 use a flat fetch address. The block
                // cache and lift key on fetch.pa; compiled probes key on RIP.
                let fetch = FetchAddr::for_mode(self.mode, self.cpu.rip, self.cpu.cs);

                // Fast path: a vcpu-private probe replaces the shared cache lookup
                // for compiled blocks. A miss falls back to `resolve` and installs the
                // result; interpreted blocks are never cached here, so they always route
                // through `resolve` (keeping the cache hit/miss counters meaningful).
                let block = match self.fast_get(self.cpu.rip) {
                    Some(entry) => {
                        // Plain (non-atomic) per-vcpu counter — the whole point of the
                        // private probe is to avoid the shared atomic bumps on this path.
                        self.fast_hits = self.fast_hits.saturating_add(1);
                        CachedBlock::Compiled { entry }
                    }
                    None => {
                        if vm.time_enabled {
                            self.record_shared_resolve(shared_reason, self.cpu.rip);
                        }
                        if !DEFAULT {
                            fp_mode.default();
                        }
                        match resolve_dispatch::<DEFAULT>(
                            vm,
                            &mut self.time_dispatch,
                            exit_word,
                            &self.engine_sections,
                            fetch,
                            self.mode,
                            if DEFAULT { 0 } else { self.cpu.mxcsr },
                        ) {
                            Ok(b) => {
                                if let CachedBlock::Compiled { entry, .. } = &b {
                                    self.fast_put(self.cpu.rip, *entry);
                                }
                                b
                            }
                            Err(exit) => return DispatchResult::Application(Ok(exit)),
                        }
                    }
                };

                if let Some(exit) = self.code_space_exit(vm) {
                    return DispatchResult::Application(Ok(exit));
                }
                match block {
                    CachedBlock::Interpreted(ir) => {
                        // Owned IR needs no execution grace. A request deferred by
                        // resolution is delivered by the existing execution boundary.
                        drop(execution);
                        if vm.time_enabled {
                            shared_reason = SharedReason::Interpreter;
                        }
                        if vm.time_enabled {
                            crate::time_stats::interpreted();
                        }
                        if !DEFAULT {
                            fp_mode.default();
                        }
                        let mut info = crate::interp::RetireInfo {
                            code_base: fetch.pa - fetch.ip,
                            consistency: vm.consistency,
                            sti_shadow: self.sti_shadow,
                            ss_shadow: self.ss_shadow & SS_HOLD != 0,
                            exit_request: Some(exit_word),
                            trace: vm.lockstep_trace.as_deref(),
                            ..Default::default()
                        };
                        let r = crate::interp::interpret_block_fp::<ROUTED, DEFAULT, $bound>(
                            &ir,
                            &mut self.cpu,
                            &vm.mem,
                            &mut self.interp_scratch,
                            &mut info,
                        );
                        // Publish retirement and shadows from this interpreted block.
                        self.retired += info.retired;
                        // Same counter as compiled code charges, so the total
                        // covers whichever tier actually ran the guest.
                        self.executed += info.retired;
                        self.sti_shadow = info.sti_shadow;
                        self.ss_shadow = u8::from(info.ss_shadow);
                        match r {
                            crate::interp::BlockResult::Continue => {
                                if BOUNDED {
                                    blocks_run += 1;
                                }
                            }
                            crate::interp::BlockResult::ModeChange => {
                                return DispatchResult::Application(Err(if BOUNDED {
                                    blocks_run + 1
                                } else {
                                    0
                                }))
                            }
                            // Application exceptions return to the embedder.
                            crate::interp::BlockResult::Exit(exit) => {
                                let exit = exit.into_exit();
                                match exit {
                                    Exit::Syscall => {
                                        return DispatchResult::Application(Ok(
                                            self.syscall_interpreted(&ir)
                                        ))
                                    }
                                    Exit::Interrupted => {
                                        return DispatchResult::Application(Ok(self.interrupted(
                                            crate::FaultPath::Helper {
                                                family: crate::FaultHelper::String,
                                                caller: crate::HelperCaller::Interpreter,
                                            },
                                            false,
                                        )));
                                    }
                                    exit @ Exit::Exception { .. } => {
                                        return DispatchResult::Application(Ok(
                                            crate::interp::qualify_lifted_exit(exit, &ir),
                                        ))
                                    }
                                    exit @ Exit::UnmappedMemory { .. } => {
                                        match self.split_application::<ROUTED, $bound>(
                                            vm,
                                            &ir,
                                            exit,
                                            fetch.pa - fetch.ip,
                                            exit_word,
                                        ) {
                                            // The rest of the block completed: one block.
                                            Ok(false) => {
                                                if BOUNDED {
                                                    blocks_run += 1;
                                                }
                                            }
                                            Ok(true) => {
                                                return DispatchResult::Application(Err(
                                                    if BOUNDED { blocks_run + 1 } else { 0 },
                                                ))
                                            }
                                            Err(exit) => {
                                                return DispatchResult::Application(Ok(exit))
                                            }
                                        }
                                    }
                                    exit => return DispatchResult::Application(Ok(exit)),
                                }
                            }
                        }
                        dispatch = exit_word.load(Ordering::Relaxed);
                        if dispatch & EXIT_REQUESTED != 0 {
                            return DispatchResult::Application(Ok(
                                self.interrupted(crate::FaultPath::Interpreter, false)
                            ));
                        }
                    }
                    CachedBlock::Compiled { entry, .. } => {
                        dispatch = exit_word.load(Ordering::Relaxed);
                        if dispatch != 0 {
                            continue;
                        }
                        if vm.time_enabled {
                            crate::time_stats::compiled();
                        }
                        let mut cur = entry;
                        let (stopped, stopped_code) = loop {
                            // Hand the block its remaining block quantum (superblocks,
                            // §12 M5): a compiled region spends 1 fuel per guest block and
                            // stops at 0; a single block ignores it. Charging the fuel it
                            // consumed (min 1) keeps `blocks_run` an exact guest-block
                            // count — identical to the interpreter, preserving §9.2 and
                            // the `RunSpec::Blocks(n)` oracle.
                            let quantum = if BOUNDED {
                                budget - blocks_run
                            } else {
                                u64::MAX
                            };
                            ctx.fuel = quantum;
                            // SAFETY: `cur` is a block compiled to this ABI, alive in
                            // the JIT arena (owned by `vm`) for the call.
                            if !DEFAULT {
                                fp_mode.compiled(self.cpu.mxcsr);
                            }
                            let code = unsafe {
                                crate::jit_abi::call_block_in_mode(cur, &mut self.cpu, &mut ctx)
                            };
                            if BOUNDED {
                                blocks_run += (quantum - ctx.fuel).max(1);
                            }
                            if !DEFAULT && !matches!(code, RET_CHAIN | RET_LINK | RET_IBTC_MISS) {
                                fp_mode.default();
                            }
                            let next;
                            match code {
                                RET_CONTINUE | RET_INTERRUPTED => break (cur, code),
                                RET_RETURN_MISS => {
                                    self.time_dispatch.indirect =
                                        self.time_dispatch.indirect.saturating_add(1);
                                    break (cur, code);
                                }
                                RET_MXCSR_CHANGED => {
                                    return DispatchResult::Application(Err(blocks_run))
                                }
                                RET_CHAIN => {
                                    // Plain per-vcpu counter, flushed once per `run`
                                    // (see `TranslationCache::add_chained`): this fires
                                    // ~1M times per frame in a real game, so a shared
                                    // atomic here is a locked RMW on the hottest path.
                                    self.chained = self.chained.saturating_add(1);
                                    next = unsafe {
                                        // SAFETY: the active execution guard pins the backend-produced chain target and its compiled-block ABI.
                                        CompiledPtr::new(ctx.next_entry as *const u8)
                                    };
                                }
                                RET_LINK => {
                                    // Snapshot BEFORE resolving: the publish
                                    // below only happens if the epoch is still this one, so
                                    // an SMC drop that lands while we resolve cannot have its
                                    // slot-clearing undone by our store.
                                    let since_epoch = self.fast_lifetime.epoch();
                                    if since_epoch != execution.epoch() {
                                        break (cur, code);
                                    }
                                    if !DEFAULT {
                                        fp_mode.default();
                                    }
                                    if vm.time_enabled {
                                        crate::time_stats::shared_resolve(
                                            SharedReason::DirectLink,
                                            PrivateMiss::Bypass,
                                        );
                                    }
                                    let resolved = resolve::<DEFAULT>(
                                        vm,
                                        &mut self.time_dispatch,
                                        exit_word,
                                        &self.engine_sections,
                                        FetchAddr::flat(self.cpu.rip),
                                        self.mode,
                                        if DEFAULT { 0 } else { self.cpu.mxcsr },
                                    );
                                    if let Some(exit) = self.code_space_exit(vm) {
                                        return DispatchResult::Application(Ok(exit));
                                    }
                                    match resolved {
                                        Ok(CachedBlock::Compiled { entry, .. }) => {
                                            let slot = ctx.link_slot;
                                            let _section = EngineSection::enter(
                                                exit_word,
                                                &self.engine_sections,
                                                CriticalSectionKind::Publish,
                                            );
                                            // SAFETY: `link_slot` is a live `Arc<AtomicU64>`
                                            // in the JIT arena, whose unit this execution pins.
                                            // Another vcpu reading the slot sees 0 or a valid
                                            // entry, never a torn value (aligned u64).
                                            let published = unsafe {
                                                vm.cache.publish_link_if_current(
                                                    since_epoch,
                                                    entry,
                                                    slot,
                                                )
                                            };
                                            drop(_section);
                                            if !published {
                                                // Invalidated under us. Publishing now would
                                                // refill a slot the drop just cleared, and
                                                // transferring would run a translation of code
                                                // the guest has rewritten. Back to the outer
                                                // loop, which runs `handle_smc` and re-resolves.
                                                break (cur, code);
                                            }
                                            // Seed the fast-resolve cache too: the next
                                            // outer-loop visit to this RIP skips `resolve`.
                                            self.fast_put(self.cpu.rip, entry);
                                            next = entry;
                                        }
                                        // Mixed backend can't chain — fall back to dispatch.
                                        Ok(CachedBlock::Interpreted(_)) => break (cur, code),
                                        Err(exit) => return DispatchResult::Application(Ok(exit)),
                                    }
                                }
                                // IBTC miss: an indirect edge whose per-site slot was
                                // empty or held a different target. Resolve the computed
                                // RIP and refill the slot with a fresh {target, entry}
                                // descriptor, unless the site is megamorphic.
                                RET_IBTC_MISS => {
                                    self.time_dispatch.indirect =
                                        self.time_dispatch.indirect.saturating_add(1);
                                    #[cfg(test)]
                                    if let Some(hook) = self.ibtc_test_hook.as_mut() {
                                        hook(false);
                                    }
                                    // Generation validation rejects retired tracked entries,
                                    // but retaining backends may use generation-zero pointers.
                                    // Keep the private fill epoch check for those entries and
                                    // for capped refills that skip slot publication entirely.
                                    let since_epoch = self.fast_lifetime.epoch();
                                    if since_epoch != execution.epoch()
                                        || since_epoch != self.fast_epoch
                                    {
                                        break (cur, code);
                                    }
                                    // Probe the vcpu-private fast cache before `resolve`.
                                    // The per-site IBTC holds ONE target, so a site
                                    // with several live targets misses here on nearly every
                                    // call — and `resolve` is an RwLock read plus a hash
                                    // lookup and a clone, where this probes two private
                                    // tags without synchronization.
                                    // Same key, same epoch invariant and same "compiled
                                    // blocks only" content as the probe the outer dispatch
                                    // loop already trusts, so a hit here is equally sound;
                                    // it skips the tier-up drain exactly as that one does.
                                    let entry = match self.fast_get(self.cpu.rip) {
                                        Some(entry) => {
                                            self.fast_hits = self.fast_hits.saturating_add(1);
                                            Some(entry)
                                        }
                                        None => {
                                            if vm.time_enabled {
                                                self.record_shared_resolve(
                                                    SharedReason::IbtcMiss,
                                                    self.cpu.rip,
                                                );
                                            }
                                            if !DEFAULT {
                                                fp_mode.default();
                                            }
                                            let resolved = resolve::<DEFAULT>(
                                                vm,
                                                &mut self.time_dispatch,
                                                exit_word,
                                                &self.engine_sections,
                                                FetchAddr::flat(self.cpu.rip),
                                                self.mode,
                                                if DEFAULT { 0 } else { self.cpu.mxcsr },
                                            );
                                            if let Some(exit) = self.code_space_exit(vm) {
                                                return DispatchResult::Application(Ok(exit));
                                            }
                                            match resolved {
                                                Ok(CachedBlock::Compiled { entry }) => {
                                                    self.fast_put(self.cpu.rip, entry);
                                                    Some(entry)
                                                }
                                                // Indirect edge into an interpreted block.
                                                Ok(CachedBlock::Interpreted(_)) => None,
                                                Err(exit) => {
                                                    return DispatchResult::Application(Ok(exit))
                                                }
                                            }
                                        }
                                    };
                                    #[cfg(test)]
                                    if let Some(hook) = self.ibtc_test_hook.as_mut() {
                                        hook(true);
                                    }
                                    // Even a fast hit can allocate during refill bookkeeping.
                                    if !DEFAULT {
                                        fp_mode.default();
                                    }
                                    match entry {
                                        Some(entry) => {
                                            let slot = ctx.link_slot;
                                            // A full map reallocates on insert: account only then,
                                            // not on every new refill entry.
                                            let full = self.ibtc_refills.len()
                                                >= self.ibtc_refills.capacity();
                                            let count = self.ibtc_refills.entry(slot).or_insert(0);
                                            let under_cap = *count < IBTC_MEGAMORPHIC_CAP;
                                            if under_cap {
                                                *count += 1;
                                            }
                                            if full {
                                                self.allocations.refills.store(
                                                    (self.ibtc_refills.capacity()
                                                        * std::mem::size_of::<(u64, u32)>())
                                                        as u64,
                                                    Ordering::Relaxed,
                                                );
                                            }
                                            if under_cap {
                                                let _section = EngineSection::enter(
                                                    exit_word,
                                                    &self.engine_sections,
                                                    CriticalSectionKind::Publish,
                                                );
                                                // SAFETY: `slot` is a live `Arc<AtomicU64>` in
                                                // the JIT arena, whose unit this execution pins;
                                                // the published descriptor is immutable and
                                                // retained through execution grace. The store is
                                                // a Release one: the compiled `ibtc_or_miss`
                                                // loads the descriptor fields *through* this
                                                // pointer (`publish_ibtc_if_current`).
                                                let published = unsafe {
                                                    vm.cache.publish_ibtc_if_current(
                                                        since_epoch,
                                                        entry,
                                                        self.cpu.rip,
                                                        slot,
                                                    )
                                                };
                                                if !published {
                                                    // Invalidated under us — see RET_LINK.
                                                    break (cur, code);
                                                }
                                            }
                                            if !under_cap && vm.cache.epoch() != since_epoch {
                                                break (cur, code);
                                            }
                                            next = entry;
                                        }
                                        // Interpreted target — leave the chain and dispatch.
                                        None => break (cur, code),
                                    }
                                }
                                RET_SYSCALL => {
                                    let path = crate::codemap::fault_path(
                                        cur.address() as usize,
                                        crate::Knowledge::Known(ctx.next_entry),
                                        false,
                                    );
                                    return DispatchResult::Application(Ok(
                                        self.syscall(path, ctx.next_entry)
                                    ));
                                }
                                RET_HLT => return DispatchResult::Application(Ok(Exit::Hlt)),
                                RET_UNMAPPED => {
                                    return DispatchResult::Application(Ok(
                                        ctx.unmapped_exit(&self.cpu, self.mode)
                                    ))
                                }
                                RET_UNMAPPED_DETAIL => {
                                    return DispatchResult::Application(Ok(ctx
                                        .detailed_unmapped_exit(
                                            &self.cpu,
                                            &vm.mem,
                                            self.mode,
                                            cur.address() as usize,
                                        )))
                                }
                                RET_EXCEPTION_DETAIL => {
                                    let exit = ctx.detailed_exception_exit(
                                        &self.cpu,
                                        &vm.mem,
                                        self.mode,
                                        cur.address() as usize,
                                    );
                                    return DispatchResult::Application(Ok(
                                        crate::fault::qualify_lifted(
                                            exit,
                                            crate::codemap::lookup_fault_info(
                                                cur.address() as usize,
                                                ctx.next_entry,
                                            )
                                            .as_ref(),
                                        ),
                                    ));
                                }
                                RET_MMIO_DEFER | RET_HOST_FAULT | RET_HOST_FAULT_DETAIL => {
                                    // Alignment recovery has no reliable data address.
                                    if code == RET_MMIO_DEFER
                                        || self.fault_entry.fault_kind()
                                            != crate::jit_abi::fault::HostFaultKind::Alignment
                                    {
                                        let pc = if code == RET_HOST_FAULT_DETAIL {
                                            ctx.next_entry as usize
                                        } else {
                                            cur.address() as usize
                                        };
                                        if let Some(info) =
                                            crate::codemap::lookup_fault_info(pc, self.cpu.rip)
                                        {
                                            info.note_partial_store(
                                                &self.cpu,
                                                &vm.mem,
                                                ctx.fault_addr,
                                            );
                                        }
                                    }
                                    let raw_fault = if code == RET_HOST_FAULT_DETAIL {
                                        self.fault_entry.raw_fault()
                                    } else {
                                        None
                                    };
                                    if code == RET_HOST_FAULT || code == RET_HOST_FAULT_DETAIL {
                                        if DEFAULT {
                                            // The landing stub may have restored non-default caller
                                            // control. No guest mode was installed in this specialization.
                                            // SAFETY: normalize before fault decoding and replay.
                                            unsafe {
                                                crate::jit_abi::fp::set_control(
                                                    crate::jit_abi::fp::default_control(),
                                                )
                                            };
                                        } else {
                                            fp_mode.host_fault();
                                        }
                                        if self.fault_entry.fault_kind()
                                            != crate::jit_abi::fault::HostFaultKind::Alignment
                                            && vm.mem.mapped_ram(ctx.fault_addr)
                                        {
                                            let exit = if code == RET_HOST_FAULT_DETAIL {
                                                ctx.detailed_host_exit(
                                                    &self.cpu, &vm.mem, self.mode,
                                                )
                                            } else {
                                                ctx.unmapped_exit(&self.cpu, self.mode)
                                            };
                                            return DispatchResult::Application(Ok(
                                                crate::fault::attach_raw_host_fault(
                                                    exit, raw_fault,
                                                ),
                                            ));
                                        }
                                    }
                                    if !DEFAULT {
                                        fp_mode.default();
                                    }
                                    // Trap-region accesses replay to produce MMIO exits.
                                    // Host faults reach replay only for unmapped addresses
                                    // or alignment faults. A misaligned locked operand
                                    // replays atomically inside one aligned 16-byte granule,
                                    // not across one (`Memory::locked_unaligned`).
                                    // Replay uses this run's memory policy in both modes.
                                    // Interpreter single-step (not the hot compiled loop):
                                    // tick the retired counter for the one instruction it
                                    // may retire (§17.6, sub-seam c).
                                    let mut info = crate::interp::RetireInfo {
                                        consistency: vm.consistency,
                                        exit_request: Some(exit_word),
                                        trace: vm.lockstep_trace.as_deref(),
                                        ..Default::default()
                                    };
                                    let original_info = if code == RET_HOST_FAULT_DETAIL {
                                        crate::codemap::lookup_fault_info(
                                            ctx.next_entry as usize,
                                            self.cpu.rip,
                                        )
                                    } else {
                                        None
                                    };
                                    let instruction_rip = self.cpu.rip;
                                    let r = crate::time_stats::HelperTimer::measure(
                                        vm.time_enabled,
                                        || {
                                            crate::interp::step_one_mode::<ROUTED, $bound>(
                                                &vm.mem,
                                                &mut self.cpu,
                                                self.mode,
                                                &mut self.interp_scratch,
                                                &mut info,
                                            )
                                        },
                                    );
                                    self.retired += info.retired;
                                    match r {
                                        StepResult::Continue => {
                                            if self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK
                                                != mxcsr_mode
                                            {
                                                return DispatchResult::Application(Err(
                                                    blocks_run,
                                                ));
                                            }
                                            break (cur, code);
                                        }
                                        StepResult::Exit(Exit::Syscall) => {
                                            return DispatchResult::Application(Ok(self.syscall(
                                                crate::FaultPath::Interpreter,
                                                instruction_rip,
                                            )));
                                        }
                                        StepResult::Exit(Exit::Interrupted) => {
                                            return DispatchResult::Application(Ok(self
                                                .interrupted(
                                                    crate::FaultPath::Helper {
                                                        family: crate::FaultHelper::String,
                                                        caller: crate::HelperCaller::Interpreter,
                                                    },
                                                    false,
                                                )));
                                        }
                                        StepResult::Exit(exit) => {
                                            return DispatchResult::Application(Ok(
                                                if code == RET_HOST_FAULT
                                                    || code == RET_HOST_FAULT_DETAIL
                                                {
                                                    crate::fault::attach_raw_host_fault(
                                                        ctx.preserve_host_replay(
                                                            exit,
                                                            original_info.as_ref(),
                                                            code == RET_HOST_FAULT_DETAIL,
                                                        ),
                                                        raw_fault,
                                                    )
                                                } else {
                                                    exit
                                                },
                                            ));
                                        }
                                    }
                                }
                                // A port-I/O instruction (`in`/`out`, §5.2): the block set
                                // RIP to the instruction; single-step it on the interpreter
                                // to produce the `Exit::PortIo` (same deferral as MMIO).
                                RET_PORTIO_DEFER => {
                                    if !DEFAULT {
                                        fp_mode.default();
                                    }
                                    let mut info = crate::interp::RetireInfo {
                                        consistency: vm.consistency,
                                        exit_request: Some(exit_word),
                                        trace: vm.lockstep_trace.as_deref(),
                                        ..Default::default()
                                    };
                                    let instruction_rip = self.cpu.rip;
                                    let r = crate::time_stats::HelperTimer::measure(
                                        vm.time_enabled,
                                        || {
                                            crate::interp::step_one_mode::<ROUTED, $bound>(
                                                &vm.mem,
                                                &mut self.cpu,
                                                self.mode,
                                                &mut self.interp_scratch,
                                                &mut info,
                                            )
                                        },
                                    );
                                    self.retired += info.retired;
                                    match r {
                                        StepResult::Continue => break (cur, code),
                                        StepResult::Exit(Exit::Syscall) => {
                                            return DispatchResult::Application(Ok(self.syscall(
                                                crate::FaultPath::Interpreter,
                                                instruction_rip,
                                            )));
                                        }
                                        StepResult::Exit(exit) => {
                                            return DispatchResult::Application(Ok(exit))
                                        }
                                    }
                                }
                                // A guest exception (`#DE` div, or a lifted `ud2`/`int3`/
                                // `int1` trap); the block set the saved RIP (fault: on the
                                // instruction, trap: past it) and stored the vector in the
                                // MemCtx out-field.
                                RET_EXCEPTION => {
                                    return DispatchResult::Application(Ok(Exit::exception(
                                        self.cpu.rip,
                                        ctx.exception_vector as u8,
                                    )))
                                }
                                other => panic!("compiled block returned invalid ABI code {other}"),
                            }
                            if BOUNDED && blocks_run >= budget {
                                if !DEFAULT {
                                    fp_mode.default();
                                }
                                return DispatchResult::Application(Ok(Exit::BudgetExhausted));
                            }
                            // Poll before replacing the just-executed unit with its
                            // successor. Only the cold edge needs its identity.
                            if exit_word.load(Ordering::Relaxed) != 0
                                || self.fast_lifetime.epoch() != execution.epoch()
                            {
                                break (cur, code);
                            }
                            cur = next;
                        };
                        if vm.time_enabled {
                            shared_reason = match stopped_code {
                                RET_RETURN_MISS => SharedReason::ReturnMiss,
                                RET_LINK => SharedReason::DirectLink,
                                RET_IBTC_MISS => SharedReason::IbtcMiss,
                                _ => SharedReason::Boundary,
                            };
                        }
                        dispatch = exit_word.load(Ordering::Relaxed);
                        if dispatch & EXIT_REQUESTED != 0 {
                            if !DEFAULT {
                                fp_mode.default();
                            }
                            return DispatchResult::Application(Ok(
                                self.interrupted_compiled(stopped, stopped_code)
                            ));
                        }
                    }
                }
            }
        }
    }
    };
}

impl Vcpu {
    machine_dispatch!(run_dispatch, false);
    machine_dispatch!(run_dispatch_bound, true);
}

impl Vcpu {
    fn deliver_event20<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        mut event: PendingEvent,
    ) -> Result<(), Exit> {
        // 8086 Family UM §2.6 Table 2-3 p. 2-26 and Single-Step p. 2-28:
        // enter the external handler before recognizing the single-step trap.
        if let Some((cs, owner, restart)) =
            self.legacy_execution.as_mut().unwrap().rep_restart20.take()
        {
            if cs == event.cs && u32::from(owner) == event.ip {
                event.ip = u32::from(restart);
            }
        }
        // Each catalogue entry supplies its own delivery policy (decision-23 §2).
        let profile = self
            .cpu_model
            .expect("twenty-bit dispatch requires an 8086-family catalogue model")
            .profile();
        let quirks = profile.quirks;
        let word_bus = crate::lift::i8086::word_bus(profile);
        // spec.md §17.10: a single-step trap meets an acceptable NMI here,
        // before the boundary's NMI step.
        let step_nmi = matches!(event.source, EventSource::SingleStep)
            && self.exit_request.word.load(Ordering::Relaxed) & NMI_EDGE != 0
            && self.nmi_gate(false);
        if quirks.step_irq_conflict_refused
            && matches!(event.source, EventSource::SingleStep)
            && step_nmi
        {
            // NEC UM Table 6-1 p. 6-1 gives priorities, not the sequence.
            self.legacy_execution.as_mut().unwrap().event_retry = Some(event);
            return Err(Exit::UnsupportedSystemContext {
                addr: self.cpu.rip,
                operation: UnsupportedSystemOperation::NecStepWithNmi,
            });
        }
        if quirks.step_irq_conflict_refused
            && matches!(event.source, EventSource::SingleStep)
            && self.pending_irq.is_some()
            && self.irq_delivery_ready()
        {
            self.legacy_execution.as_mut().unwrap().event_retry = Some(event);
            return Err(Exit::UnsupportedSystemContext {
                addr: self.cpu.rip,
                operation: UnsupportedSystemOperation::NecStepWithInterrupt,
            });
        }
        let mut trap = matches!(event.source, EventSource::SingleStep)
            || (quirks.step_interrupt_handler && self.cpu.rflags_system & 0x100 != 0);
        // 8086: an exception taken with TF meets an acceptable NMI after its
        // own frame, once that delivery has ended the faulting instruction's
        // shadows.
        let mut nmi_after = quirks.step_interrupt_handler
            && trap
            && matches!(event.source, EventSource::Exception { .. });
        if quirks.step_interrupt_handler && step_nmi {
            // 8086 Family UM §2.6 p. 2-28 ("either internal or external");
            // AP-67 Fig. 3E3a p. A-29: the NMI frame, then the step frame, so
            // the step routine returns into the unstepped NMI handler. NMI
            // wins over a queued IRQ, which waits behind IF = 0. After a
            // software interrupt, AP-67 p. A-28 and Fig. 3E3b p. A-29: no step
            // frame; stepping resumes after the interrupting instruction.
            if self.accept_nmi() {
                event.source = EventSource::Nmi { shutdown: false };
                trap = !event.software;
            }
        } else if quirks.step_interrupt_handler
            && matches!(event.source, EventSource::SingleStep)
            && self.irq_delivery_ready()
        {
            if let Some(vector) = self.pending_irq {
                event.source = EventSource::Irq(vector);
            }
        }
        loop {
            let vector = match event.source {
                EventSource::SingleStep => 1,
                EventSource::Irq(vector) | EventSource::Exception { vector, .. } => vector,
                // 8086 Family UM §2.6 p. 2-24, Fig. 2-30 p. 2-25; NEC UM
                // Table 6-1 p. 6-1: vector 2, no INTA cycle.
                EventSource::Nmi { .. } => 2,
            };
            // NEC V20/V30 UM §6 p. 6-1, §8 p. 8-4: an interrupt taken in 8080
            // mode pushes the PSW with MD = 0, then sets MD = 1; standby ends.
            let emulation = self.cpu.legacy.reserved & crate::legacy::NEC_EMULATION != 0;
            let flags = match crate::interp::i8086::interrupt::<ROUTED, ORDER, false>(
                &mut self.cpu,
                &vm.mem,
                vector,
                event.ip as u16,
                if emulation {
                    quirks.real_flags_set_mask & 0x7fff
                } else {
                    quirks.real_flags_set_mask
                },
                word_bus,
            ) {
                Ok(flags) => flags,
                Err(exit) => {
                    self.legacy_execution.as_mut().unwrap().event_retry = Some(event);
                    return Err(exit);
                }
            };
            if self.delivery_log.is_some() {
                self.record_delivery(
                    vector,
                    delivery_kind(event.source),
                    event.origin,
                    None,
                    Interrupted::Frame20 { flags },
                );
            }
            if emulation {
                self.cpu.legacy.reserved &=
                    !(crate::legacy::NEC_EMULATION | crate::legacy::NEC_STANDBY);
                let execution = self.legacy_execution.as_mut().unwrap();
                execution.nec_escape = None;
                execution.nec_refusal = None;
                execution.nec_entry = None;
            }
            let stepped = matches!(event.source, EventSource::SingleStep);
            self.finish_legacy_event(event, None);
            if std::mem::take(&mut nmi_after)
                && self.exit_request.word.load(Ordering::Relaxed) & NMI_EDGE != 0
                && self.nmi_gate(false)
                && self.accept_nmi()
            {
                // AP-67 p. A-28, Fig. 3E3b p. A-29: the exception's frame,
                // then the NMI frame, and no step frame.
                trap = false;
                event = PendingEvent {
                    irq_consumed: false,
                    software: false,
                    after_nmi: false,
                    source: EventSource::Nmi { shutdown: false },
                    ip: self.cpu.rip as u32,
                    cs: self.cpu.cs,
                    origin: self.delivery_origin(self.cpu.cs, self.cpu.rip as u32),
                };
            } else if trap && !stepped {
                event = PendingEvent {
                    irq_consumed: false,
                    software: false,
                    after_nmi: false,
                    source: EventSource::SingleStep,
                    ip: self.cpu.rip as u32,
                    cs: self.cpu.cs,
                    origin: self.delivery_origin(self.cpu.cs, self.cpu.rip as u32),
                };
            } else {
                return Ok(());
            }
        }
    }
}

#[cfg(test)]
#[allow(deprecated)] // Compatibility selector witnesses.
mod tests;

#[cfg(test)]
mod virtual8086_key_tests;

#[cfg(test)]
mod shape_tests;

#[cfg(test)]
#[path = "legacy/exit_census.rs"]
mod exit_census;

// The return-link witnesses count the links followed after a near RET.
#[cfg(test)]
impl Vcpu {
    fn note_link_exit(&mut self, ir: &IrBlock) {
        if let Some(execution) = self.legacy_execution.as_mut() {
            execution.links.after_return = links::ends_near_return(ir);
        }
    }
}

#[cfg(test)]
#[path = "legacy/link_witness.rs"]
mod link_witness;
