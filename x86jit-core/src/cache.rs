//! Translation cache keyed by [`BlockKey`] — guest address, decode mode and SIMD FP mode (§9.1, §17.4).

use std::collections::{HashMap, HashSet};
#[path = "cache_hash.rs"]
pub(crate) mod cache_hash;
#[path = "cache_shards.rs"]
mod cache_shards;
use cache_shards::DispatchMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::ir::IrBlock;
use crate::lift::CpuMode;
use crate::vm::invalidation::{Event, SourceGeneration};

/// Translation-cache key (§17.4): the same guest bytes decode and lift differently per
/// decode mode (mode × CS.D), and numerical operations depend on MXCSR.RC/FTZ/DAZ.
/// Machine Direct blocks additionally distinguish their namespace and A20 line
/// assumption in reserved `mxcsr_mode` bits. Checked blocks have private keys.
/// Segment bases stay runtime inputs; Direct cache hits also guard the decode IP
/// and MachineContext before execution.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct BlockKey {
    pub guest_addr: u64,
    pub mode: CpuMode,
    /// RC | FTZ | DAZ (SDM Vol 1 §10.2.3); bits 31/30 select Machine Direct/A20 off.
    pub mxcsr_mode: u32,
}

impl std::hash::Hash for BlockKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.guest_addr.hash(state);
        // Keep the two-word hash stream: the decode discriminator occupies the
        // low byte, leaving the upper bits for the SIMD specialization.
        ((u64::from(self.mxcsr_mode) << 8) | self.mode as u64).hash(state);
    }
}

impl BlockKey {
    /// Interpreted Machine Direct namespace; Application hash streams stay fixed.
    pub fn machine_direct(guest_addr: u64, mxcsr: u32, a20_enabled: bool) -> Self {
        Self {
            guest_addr,
            mode: CpuMode::Real16,
            mxcsr_mode: (mxcsr & crate::interp::softfloat::MODE_MASK)
                | (1 << 31)
                | (u32::from(!a20_enabled) << 30),
        }
    }

    pub fn new(guest_addr: u64, mode: CpuMode) -> Self {
        Self {
            guest_addr,
            mode,
            mxcsr_mode: 0,
        }
    }
    pub fn with_mxcsr(guest_addr: u64, mode: CpuMode, mxcsr: u32) -> Self {
        Self {
            guest_addr,
            mode,
            mxcsr_mode: mxcsr & crate::interp::softfloat::MODE_MASK,
        }
    }
}

/// A compiled Machine block's identity (decision-27 §1, decision-30 §2): what
/// its bytes and its lowering depend on. Machine units live in their own map
/// and span-index instance beside Application's, so [`BlockKey`], its hash
/// stream and the dispatch map are unchanged.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct MachineBlockKey {
    /// The post-A20 bus address of `decode_ip`.
    pub(crate) physical_pc: u64,
    pub(crate) decode_ip: u32,
    pub(crate) model_semantics_id: u64,
    /// Regime, CS.D, SS.B, address bits, segment class, CPL, PG, A20, CR0.AM.
    pub(crate) flags: u32,
    pub(crate) mxcsr_mode: u32,
    /// The block's extent: its byte length and instruction count. A unit's
    /// sources are its own bytes, so a patch of the instruction that ended
    /// its block leaves it valid while the next lift at the same address
    /// runs further (xj-to9.80); the extent keeps that lift from entering it.
    pub(crate) guest_len: u32,
    pub(crate) icount: u32,
    /// The CS cache the lift read (decision-34 §4): base, limit and
    /// attributes. Zero for Flat32, whose class implies it; a real-mode
    /// Direct block names its reset-style cache (base = CS << 4).
    pub(crate) code_segment: (u32, u32, u16),
}

// The maps of Machine units are probed on every entry the per-vCPU memo does
// not hold and on every drop; their keys are the engine's own values, as the
// dispatch map's (`cache_hash`). The derived `Hash` covers every field.
type MachineHasher = std::hash::BuildHasherDefault<cache_hash::BlockHasher>;
type MachineMap<V> = HashMap<MachineBlockKey, V, MachineHasher>;

/// A compiled entry address and its allocation generation.
///
/// Manually `Send + Sync`: compiled code is read-only and executable from any
/// thread. This identity does not own storage (§9.1). Execution must be protected
/// by the backend's code-lifetime domain before pointer resolution
/// through the final call and cold fault handling.
#[derive(Copy, Clone)]
pub struct CompiledPtr(pub *const u8, u64);

impl CompiledPtr {
    /// An entry owned by a backend which retains code indefinitely. Reclaiming
    /// backends must instead return the entry from `CodeLifetime::register`'s unit.
    pub const fn new(address: *const u8) -> Self {
        Self(address, 0)
    }

    pub const fn generation(self) -> u64 {
        self.1
    }

    pub(crate) const fn with_generation(address: *const u8, generation: u64) -> Self {
        Self(address, generation)
    }
}

// SAFETY: see the type-level comment.
unsafe impl Send for CompiledPtr {}
unsafe impl Sync for CompiledPtr {}

/// A materialized block. The backend produces it; the dispatcher executes it
/// uniformly by matching on the variant (§8).
#[derive(Clone)]
pub enum CachedBlock {
    Interpreted(Arc<IrBlock>),
    Compiled { entry: CompiledPtr },
}

// A sparse radix directory avoids hashing on a byte-coverage miss. Its height
// grows with the highest page number, bounded by 13 nibbles for a u64 address.
#[derive(Default)]
struct CoverageIndex {
    root: Option<CoverageNode>,
    height: u32,
    bytes: u64,
    // The overlap counts the last page to stop sharing bytes released, all
    // zero, for the next overlap (xj-to9.71): a loop that relifts overlapping
    // units reallocates none. Outside `bytes`: it covers no page.
    spare_extra: Option<Box<ExtraCoverage>>,
    #[cfg(test)]
    uncovered_ranges: usize,
}

enum CoverageNode {
    Branch(Box<[Option<CoverageNode>; 16]>),
    Page(Box<PageCoverage>),
}

struct PageCoverage {
    bits: [u64; 64],
    // Only overlapping spans need counts beyond the first reference. Disjoint
    // translations on the same page retain the bitmap's compact representation.
    extra: Option<Box<ExtraCoverage>>,
}

struct ExtraCoverage {
    // Two exact extra-reference counts per byte; overflow stores the excess
    // above 15 and is always consumed before the packed count is decremented.
    counts: [u8; 2048],
    overflow: Vec<(u16, usize)>,
    shared_bytes: u16,
}

impl ExtraCoverage {
    fn bytes(&self) -> u64 {
        (std::mem::size_of::<Self>()
            + self.overflow.capacity() * std::mem::size_of::<(u16, usize)>()) as u64
    }

    fn increment(&mut self, byte: usize) {
        let shift = (byte % 2) * 4;
        let count = (self.counts[byte / 2] >> shift) & 15;
        if count == 15 {
            if let Some((_, excess)) = self
                .overflow
                .iter_mut()
                .find(|(b, _)| usize::from(*b) == byte)
            {
                *excess = excess.checked_add(1).expect("coverage count exhausted");
            } else {
                self.overflow.push((byte as u16, 1));
            }
        } else {
            self.shared_bytes += u16::from(count == 0);
            self.counts[byte / 2] += 1 << shift;
        }
    }

    fn decrement(&mut self, byte: usize) -> bool {
        let shift = (byte % 2) * 4;
        let count = (self.counts[byte / 2] >> shift) & 15;
        if count == 0 {
            return false;
        }
        if count == 15 {
            if let Some(i) = self
                .overflow
                .iter()
                .position(|(b, _)| usize::from(*b) == byte)
            {
                self.overflow[i].1 -= 1;
                if self.overflow[i].1 == 0 {
                    self.overflow.swap_remove(i);
                    if self.overflow.is_empty() {
                        self.overflow = Vec::new();
                    }
                }
                return true;
            }
        }
        self.counts[byte / 2] -= 1 << shift;
        self.shared_bytes -= u16::from(count == 1);
        true
    }
}

impl CoverageIndex {
    fn page(&self, page: u64) -> Option<&[u64; 64]> {
        if page >> (self.height * 4) != 0 {
            return None;
        }
        let mut node = self.root.as_ref()?;
        for level in (0..self.height).rev() {
            let CoverageNode::Branch(children) = node else {
                unreachable!()
            };
            node = children[((page >> (level * 4)) & 15) as usize].as_ref()?;
        }
        let CoverageNode::Page(bits) = node else {
            unreachable!()
        };
        Some(&bits.bits)
    }

    fn set_page(&mut self, page: u64, bits: [u64; 64]) {
        while page >> (self.height * 4) != 0 {
            if let Some(root) = self.root.take() {
                let mut children = Box::new(std::array::from_fn(|_| None));
                children[0] = Some(root);
                self.bytes += std::mem::size_of_val(&*children) as u64;
                self.root = Some(CoverageNode::Branch(children));
            }
            self.height += 1;
        }
        fn set(
            node: &mut Option<CoverageNode>,
            height: u32,
            page: u64,
            bits: [u64; 64],
            bytes: &mut u64,
        ) {
            if height == 0 {
                if node.is_none() {
                    *bytes += std::mem::size_of::<PageCoverage>() as u64;
                }
                if let Some(CoverageNode::Page(current)) = node {
                    current.bits = bits;
                } else {
                    *node = Some(CoverageNode::Page(Box::new(PageCoverage {
                        bits,
                        extra: None,
                    })));
                }
                return;
            }
            if node.is_none() {
                let children = Box::new(std::array::from_fn(|_| None));
                *bytes += std::mem::size_of_val(&*children) as u64;
                *node = Some(CoverageNode::Branch(children));
            }
            let Some(CoverageNode::Branch(children)) = node else {
                unreachable!()
            };
            set(
                &mut children[((page >> ((height - 1) * 4)) & 15) as usize],
                height - 1,
                page,
                bits,
                bytes,
            );
        }
        set(&mut self.root, self.height, page, bits, &mut self.bytes);
    }

    fn page_mut(&mut self, page: u64) -> &mut PageCoverage {
        let mut node = self.root.as_mut().unwrap();
        for level in (0..self.height).rev() {
            let CoverageNode::Branch(children) = node else {
                unreachable!()
            };
            node = children[((page >> (level * 4)) & 15) as usize]
                .as_mut()
                .unwrap();
        }
        let CoverageNode::Page(coverage) = node else {
            unreachable!()
        };
        coverage
    }

    fn cover(&mut self, page: u64, lo: usize, hi: usize) {
        if self.page(page).is_none() {
            let mut bits = [0; 64];
            cover_page(&mut bits, lo, hi);
            self.set_page(page, bits);
            return;
        }
        let mut spare = self.spare_extra.take();
        let coverage = self.page_mut(page);
        let before = coverage.extra.as_ref().map_or(0, |extra| extra.bytes());
        for word in lo / 64..=(hi - 1) / 64 {
            let mask = page_word_mask(word, lo, hi);
            let mut shared = coverage.bits[word] & mask;
            if shared != 0 {
                let extra = coverage.extra.get_or_insert_with(|| {
                    spare.take().unwrap_or_else(|| {
                        Box::new(ExtraCoverage {
                            counts: [0; 2048],
                            overflow: Vec::new(),
                            shared_bytes: 0,
                        })
                    })
                });
                while shared != 0 {
                    extra.increment(word * 64 + shared.trailing_zeros() as usize);
                    shared &= shared - 1;
                }
            }
            coverage.bits[word] |= mask;
        }
        let after = coverage.extra.as_ref().map_or(0, |extra| extra.bytes());
        self.bytes = self.bytes - before + after;
        self.spare_extra = spare;
    }

    fn uncover(&mut self, page: u64, lo: usize, hi: usize) {
        #[cfg(test)]
        {
            self.uncovered_ranges += 1;
        }
        let coverage = self.page_mut(page);
        let before = coverage.extra.as_ref().map_or(0, |extra| extra.bytes());
        for word in lo / 64..=(hi - 1) / 64 {
            let mask = page_word_mask(word, lo, hi);
            let mut keep = 0;
            if let Some(extra) = coverage.extra.as_mut() {
                let mut shared = mask;
                while shared != 0 {
                    let bit = shared.trailing_zeros() as usize;
                    if extra.decrement(word * 64 + bit) {
                        keep |= 1 << bit;
                    }
                    shared &= shared - 1;
                }
            }
            coverage.bits[word] = (coverage.bits[word] & !mask) | keep;
        }
        let mut released = None;
        if coverage
            .extra
            .as_ref()
            .is_some_and(|extra| extra.shared_bytes == 0)
        {
            released = coverage.extra.take();
        }
        let after = coverage.extra.as_ref().map_or(0, |extra| extra.bytes());
        self.bytes = self.bytes - before + after;
        // No byte is shared: every count is zero and the overflow is consumed.
        // One with overflow capacity is freed, so a reused one accounts as new.
        if self.spare_extra.is_none() {
            self.spare_extra = released.filter(|extra| extra.overflow.capacity() == 0);
        }
    }

    fn remove_page(&mut self, page: u64) {
        fn remove(node: &mut Option<CoverageNode>, height: u32, page: u64, bytes: &mut u64) {
            let Some(current) = node else { return };
            match current {
                CoverageNode::Page(coverage) => {
                    *bytes -= std::mem::size_of::<PageCoverage>() as u64;
                    *bytes -= coverage.extra.as_ref().map_or(0, |extra| extra.bytes());
                }
                CoverageNode::Branch(children) => {
                    remove(
                        &mut children[((page >> ((height - 1) * 4)) & 15) as usize],
                        height - 1,
                        page,
                        bytes,
                    );
                    if children.iter().any(Option::is_some) {
                        return;
                    }
                    *bytes -= std::mem::size_of_val(&**children) as u64;
                }
            }
            *node = None;
        }
        if page >> (self.height * 4) == 0 {
            remove(&mut self.root, self.height, page, &mut self.bytes);
        }
        if self.root.is_none() {
            self.height = 0;
        }
    }
}

fn page_word_mask(word: usize, lo: usize, hi: usize) -> u64 {
    (u64::MAX << (lo.saturating_sub(word * 64))) & (u64::MAX >> (64 - (hi - word * 64).min(64)))
}

fn cover_page(bits: &mut [u64; 64], lo: usize, hi: usize) {
    if lo < hi {
        for (word, value) in bits
            .iter_mut()
            .enumerate()
            .take((hi - 1) / 64 + 1)
            .skip(lo / 64)
        {
            *value |= page_word_mask(word, lo, hi);
        }
    }
}

// Bounds fit in 13 bits each, including the exclusive page end (4096).
// A second span sets the fallback bit: its gaps are checked against units.
struct PageSpans(u32);

impl PageSpans {
    fn new(lo: usize, hi: usize) -> Self {
        Self(lo as u32 | ((hi as u32) << 13))
    }

    fn extend(&mut self, lo: usize, hi: usize) {
        *self = Self(Self::new(lo.min(self.lo()), hi.max(self.hi())).0 | (1 << 26));
    }

    fn lo(&self) -> usize {
        (self.0 & 8191) as usize
    }
    fn hi(&self) -> usize {
        ((self.0 >> 13) & 8191) as usize
    }
}

// HashMap's public capacity excludes its empty buckets. Include those buckets
// and control bytes (including the trailing group), but not allocator metadata.
// Deletion can lower reported capacity without freeing buckets: retain the
// largest allocation estimate until the owning table is dropped.
fn table_bytes<T>(capacity: usize) -> u64 {
    if capacity == 0 {
        return 0;
    }
    let buckets = (capacity + 1).next_power_of_two();
    (buckets * (std::mem::size_of::<T>() + 1) + 16) as u64
}

struct PageMembership<K, S> {
    entries: HashMap<K, PageSpans, S>,
    bytes: u64,
}

/// The byte coverage of one key namespace's units: Application units under
/// [`BlockKey`], compiled Machine units under [`MachineBlockKey`]
/// (decision-30 §2), in two instances under the one spans lock.
struct SourceIndex<K = BlockKey, S = std::hash::RandomState> {
    coverage: CoverageIndex,
    allocation_bytes: u64,
    units_bytes: u64,
    pages_bytes: u64,
    units: HashMap<K, Vec<(u64, u32)>, S>,
    pages: HashMap<u64, PageMembership<K, S>, S>,
}

impl<K, S: Default> Default for SourceIndex<K, S> {
    fn default() -> Self {
        Self {
            coverage: CoverageIndex::default(),
            allocation_bytes: 0,
            units_bytes: 0,
            pages_bytes: 0,
            units: HashMap::default(),
            pages: HashMap::default(),
        }
    }
}

/// Exact bytes owned by a lifted source proof, then shared with its request
/// and publication. Reconciliation may advance the owning proof's generation;
/// it never changes this validated lift generation or this byte image.
// Optimization row: lift images.
pub(crate) struct MachineLiftImage {
    pub(crate) key: MachineBlockKey,
    pub(crate) generation: SourceGeneration,
    // Only the owning proof may advance this, after its normal source
    // reconciliation. Reading the cache's generation alone grants no validity.
    validated: AtomicU64,
    bytes: Vec<u8>,
    #[cfg(feature = "test-hooks")]
    live: Option<Arc<AtomicU64>>,
}
impl MachineLiftImage {
    fn valid_for(&self, key: &MachineBlockKey, generation: SourceGeneration) -> bool {
        self.key == *key && self.generation <= generation && self.validated() == generation
    }

    fn validated(&self) -> SourceGeneration {
        SourceGeneration::new(self.validated.load(Ordering::Relaxed))
    }

    pub(crate) fn reconcile(&self, generation: SourceGeneration) {
        self.validated
            .fetch_max(generation.get(), Ordering::Relaxed);
    }
    pub(crate) fn weight(&self) -> usize {
        std::mem::size_of::<Self>() + 2 * std::mem::size_of::<usize>() + self.bytes.capacity()
    }
}
impl std::ops::Deref for MachineLiftImage {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}
#[cfg(feature = "test-hooks")]
impl Drop for MachineLiftImage {
    fn drop(&mut self) {
        if let Some(live) = &self.live {
            live.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

// Cold part of a shared Direct proof: it owns the very IR registered in the
// shared map. There is no separate capacity or eviction policy; removing or
// replacing that proof removes this owner under the same spans lock.
struct SharedMachineProof {
    ir: Arc<IrBlock>,
    image: Arc<MachineLiftImage>,
}

/// One compiled Machine unit (decision-30 §2), the value of the Machine map
/// under its key: what it runs, what it was compiled from, and whether it is
/// entered. Its sources are in the span index, in the published or the
/// suspect coverage as `state` says. Created by `publish_machine` from its
/// request's record; suspended by a store into its sources and revived by an
/// equal fresh lift (decision-27, amendment of 2026-11-30); dropped by
/// retirement, a clear and a code-lifetime teardown. Changed only under the
/// spans lock and the Machine map's, both exclusive.
// Optimization row: suspect units.
pub(crate) struct MachineUnit {
    // `Compiled`: `publish_machine` publishes no other block.
    block: CachedBlock,
    // The block it was compiled from, when it reads a field live: its sources
    // leave the field out (`target_ir`).
    live_ir: Option<Arc<IrBlock>>,
    // The bytes it was compiled from. Without them a store retires it.
    image: Option<Arc<MachineLiftImage>>,
    state: UnitState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnitState {
    /// Entered, its sources in `MachineSpans::cached`.
    Published,
    /// Revoked by a store into its sources, kept for a fresh lift to compare
    /// with; its sources in `MachineSpans::suspect`, `age` its place in
    /// `MachineSpans::suspect_order`.
    Suspect { age: u64 },
}

impl MachineUnit {
    pub(crate) fn entry(&self) -> CompiledPtr {
        let CachedBlock::Compiled { entry } = self.block else {
            unreachable!("a Machine unit is compiled");
        };
        entry
    }

    /// The block to walk for the deferred rest of a chained entry of this
    /// unit that `lookup`, the block its turn resolved, entered: `lookup`,
    /// unless the unit reads a field live. A unit that bakes its bytes owns
    /// them all: any store into them revokes the unit and its chain edges
    /// before a lift of them goes stale. One that reads a field live outlives
    /// the field's demotion, kept as a suspect whose other bytes were
    /// rewritten unchanged, while `lookup` bakes the field's value: a patch of
    /// the field then drops `lookup`'s proof, but not the unit nor its edges.
    /// The block the unit was compiled from reads live exactly what the unit
    /// does (decision-31 §2.2, amendment of 2026-12-01).
    pub(crate) fn target_ir<'a>(&'a self, lookup: &'a Arc<IrBlock>) -> &'a Arc<IrBlock> {
        self.live_ir.as_ref().unwrap_or(lookup)
    }

    fn is_suspect(&self) -> bool {
        matches!(self.state, UnitState::Suspect { .. })
    }
}

/// The compiled Machine units' share of the span index (decision-30 §2):
/// coverage, in-flight requests and suppressed keys, as Application's.
#[derive(Default)]
struct MachineSpans {
    shared_images: HashMap<BlockKey, SharedMachineProof>,
    shared_image_bytes: u64,
    cached: SourceIndex<MachineBlockKey, MachineHasher>,
    pending_sources: SourceIndex<MachineBlockKey, MachineHasher>,
    pending: MachineMap<MachineRequest>,
    interpreter_only: HashSet<MachineBlockKey, MachineHasher>,
    // The sources of the suspect units ([`UnitState::Suspect`]); `cached`
    // holds those of the published ones and of interpreter-only keys.
    suspect: SourceIndex<MachineBlockKey, MachineHasher>,
    // The suspects by age, the oldest retired first at the cap.
    suspect_order: std::collections::BTreeMap<u64, MachineBlockKey>,
    next_suspect: u64,
    // Each cache owner charges the full allocation, of a byte image or of a
    // unit's block; sharing can only lower retained memory relative to this
    // conservative weight. The owners are the units' and the requests'
    // records ([`MachineUnit`], [`MachineRequest`]).
    snapshot_bytes: u64,
    #[cfg(feature = "test-hooks")]
    missing_images: MachineMap<&'static str>,
}

impl MachineSpans {
    fn bytes(&self) -> u64 {
        self.shared_image_bytes
            + table_bytes::<(BlockKey, SharedMachineProof)>(self.shared_images.capacity())
            + self.cached.bytes()
            + self.pending_sources.bytes()
            + self.suspect.bytes()
            + (self.suspect_order.len()
                * (std::mem::size_of::<(u64, MachineBlockKey)>()
                    + 3 * std::mem::size_of::<usize>())
                * 2) as u64
            + self.snapshot_bytes
    }

    /// Charge a record's byte image and block.
    fn charge(&mut self, image: Option<&Arc<MachineLiftImage>>, ir: Option<&Arc<IrBlock>>) {
        self.snapshot_bytes +=
            image.map_or(0, |image| image.weight() as u64) + ir.map_or(0, |ir| ir_weight(ir));
    }

    /// Release what [`Self::charge`] charged.
    fn discharge(&mut self, image: Option<Arc<MachineLiftImage>>, ir: Option<Arc<IrBlock>>) {
        self.snapshot_bytes -=
            image.map_or(0, |image| image.weight() as u64) + ir.as_deref().map_or(0, ir_weight);
    }

    /// Forget `key`'s request: its record, charge and sources.
    fn take_request(&mut self, key: &MachineBlockKey) -> Option<(MachineRequest, Option<Sources>)> {
        let request = self.pending.remove(key)?;
        self.discharge(request.image.clone(), request.tier.live_ir.clone());
        Some((request, self.pending_sources.remove(key)))
    }

    /// Cancel `key`'s request after a store into its sources: the record
    /// stays, so that its completion is refused, and releases the rest.
    fn cancel_request(&mut self, key: &MachineBlockKey) {
        let request = self.pending.get_mut(key).unwrap();
        request.tier.cancelled = true;
        let (image, ir) = (request.image.take(), request.tier.live_ir.take());
        self.discharge(image, ir);
        self.pending_sources.remove(key);
    }

    /// Suspend a published `unit` of `key` after a store into its sources
    /// (decision-27, amendment of 2026-11-30). With `sources_moved` the
    /// caller moves the whole published index to the suspect one.
    fn suspend(&mut self, key: MachineBlockKey, unit: &mut MachineUnit, sources_moved: bool) {
        debug_assert_eq!(unit.state, UnitState::Published);
        if !sources_moved {
            let sources = self.cached.remove(&key).unwrap();
            self.suspect.insert(key, sources);
        }
        let age = self.next_suspect;
        self.next_suspect = age.checked_add(1).expect("suspect sequence exhausted");
        self.suspect_order.insert(age, key);
        unit.state = UnitState::Suspect { age };
    }

    /// Publish a suspect `unit` of `key` again: a fresh lift compared equal.
    fn revive(&mut self, key: MachineBlockKey, unit: &mut MachineUnit) {
        let UnitState::Suspect { age } = unit.state else {
            unreachable!("only a suspect is revived");
        };
        let sources = self.suspect.remove(&key).unwrap();
        self.suspect_order.remove(&age);
        self.cached.insert(key, sources);
        unit.state = UnitState::Published;
    }

    /// The sources a retired `unit` of `key` leaves, removed unless
    /// `deferred` (a whole-index clear follows); with `unit` `None`, an
    /// interpreter-only key's. Their count.
    fn retire_sources(
        &mut self,
        key: &MachineBlockKey,
        unit: Option<&MachineUnit>,
        deferred: bool,
    ) -> usize {
        if deferred {
            return self
                .cached
                .units
                .get(key)
                .or_else(|| self.suspect.units.get(key))
                .map_or(0, Vec::len);
        }
        if let Some(sources) = self.cached.remove(key) {
            return sources.len();
        }
        let sources = self.suspect.remove(key);
        if let (Some(_), Some(UnitState::Suspect { age })) = (&sources, unit.map(|u| u.state)) {
            self.suspect_order.remove(&age);
        }
        sources.map_or(0, |sources| sources.len())
    }

    #[cold]
    #[inline(never)]
    fn coverage_overlap(&self, lo: u64, hi: u64) -> (bool, bool) {
        let mut overlap = (false, false);
        for index in [&self.cached, &self.pending_sources] {
            if index.coverage.root.is_some() {
                let (o, p) = index.coverage_overlap(lo, hi);
                overlap = (overlap.0 || o, overlap.1 || p);
            }
        }
        overlap
    }

    #[cold]
    #[inline(never)]
    fn has_units(&self, lo: u64, hi: u64) -> bool {
        self.cached.has_units(lo, hi) || self.pending_sources.has_units(lo, hi)
    }
}

// One lock protects both span indices and pending sources. Lock order is
// spans -> map -> hotness, with atomic page-tag publication (§10, §17.4).
#[derive(Default)]
struct SpanIndex {
    cached: SourceIndex,
    pending_sources: SourceIndex,
    pending: HashMap<BlockKey, PendingTierUp>,
    pending_bytes: u64,
    suppression_bytes: u64,
    next_request: u64,
    interpreter_only: HashSet<BlockKey>,
    // Allocated by the first Machine request or shared compiling proof:
    // until then every Machine check on the interpreter's code-write paths is one test of this, and
    // a VM that compiles no Machine code allocates nothing for it.
    machine: Option<Box<MachineSpans>>,
    // Kept between invalidations, so a steady self-modifying loop allocates
    // nothing for them (xj-to9.71): the victim list of a drained write, and
    // dropped single-span lists for `TranslationCache::insert_checked_span`.
    victims: Vec<BlockKey>,
    spare_spans: Vec<Vec<(u64, u32)>>,
}

impl SpanIndex {
    /// The coverage overlap of the pending sources and, once a Machine
    /// request was made, of the Machine units and their requests.
    #[inline(never)]
    fn secondary_overlap(&self, lo: u64, hi: u64) -> (bool, bool) {
        let mut overlap = if self.pending_sources.coverage.root.is_none() {
            (false, false)
        } else {
            self.pending_sources.coverage_overlap(lo, hi)
        };
        if let Some(machine) = &self.machine {
            let (o, p) = machine.coverage_overlap(lo, hi);
            overlap = (overlap.0 || o, overlap.1 || p);
        }
        overlap
    }

    /// The Machine share, allocated on first use (a Machine request).
    fn machine_spans(&mut self) -> &mut MachineSpans {
        self.machine.get_or_insert_with(Box::default)
    }

    fn insert(&mut self, key: BlockKey, spans: Vec<(u64, u32)>) {
        if self.machine.is_some() {
            self.remove_image(&key);
        }
        self.interpreter_only.remove(&key);
        self.cached.insert(key, spans);
    }

    #[cold]
    fn remove_image(&mut self, key: &BlockKey) {
        if let Some(machine) = &mut self.machine {
            if let Some(proof) = machine.shared_images.remove(key) {
                machine.shared_image_bytes -= proof.image.weight() as u64;
            }
        }
    }

    fn coverage_bytes(&self) -> u64 {
        self.cached.bytes()
            + self.pending_sources.bytes()
            + self.pending_bytes
            + self.suppression_bytes
            + self.machine.as_ref().map_or(0, |machine| machine.bytes())
    }
}

/// Why [`TranslationCache::begin_machine_tier_up`] claimed no request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unclaimed {
    /// The key is interpreter-only after a deterministic compile failure.
    Suppressed,
    /// A request for the key is in flight.
    InFlight,
    /// A code write moved the proof generation past the requester's.
    Generation,
}

/// The weight a retained block is charged with.
fn ir_weight(ir: &IrBlock) -> u64 {
    (std::mem::size_of::<IrBlock>()
        + 2 * std::mem::size_of::<usize>()
        + ir.ops.capacity() * std::mem::size_of::<crate::IrOp>()) as u64
}

struct PendingTierUp {
    // A Machine request's block that reads a field live, until it publishes
    // (`MachineUnit`). `None` once cancelled.
    live_ir: Option<Arc<IrBlock>>,
    queued_at: Option<crate::time_stats::MonotonicTime>,
    id: u64,
    cancelled: bool,
    generation: u64,
}

/// A Machine request's record: an Application request's, and the byte image
/// of the lift it compiles, which its unit keeps (`MachineUnit`). `None` once
/// cancelled.
struct MachineRequest {
    tier: PendingTierUp,
    image: Option<Arc<MachineLiftImage>>,
}

/// A unit's or a request's guest byte spans, `(start, len)`.
type Sources = Vec<(u64, u32)>;

fn span_pages(start: u64, len: u32) -> std::ops::RangeInclusive<u64> {
    (start >> crate::memory::CODE_PAGE_BITS)
        ..=(start.saturating_add(u64::from(len).saturating_sub(1)) >> crate::memory::CODE_PAGE_BITS)
}

impl<K: Copy + Eq + std::hash::Hash, S: std::hash::BuildHasher + Clone> SourceIndex<K, S> {
    fn bytes(&self) -> u64 {
        self.coverage.bytes + self.allocation_bytes + self.units_bytes + self.pages_bytes
    }

    fn insert(&mut self, key: K, spans: Vec<(u64, u32)>) {
        self.remove(&key);
        for &(start, len) in &spans {
            if len != 0 {
                for page in span_pages(start, len) {
                    let base = page << crate::memory::CODE_PAGE_BITS;
                    let lo = start.saturating_sub(base) as usize;
                    let hi = start
                        .saturating_add(u64::from(len))
                        .saturating_sub(base)
                        .min(4096) as usize;
                    // Keep the source index's hash builder when a page table is
                    // recreated after invalidation; no fresh seed is needed.
                    let membership = self.pages.entry(page).or_insert_with(|| PageMembership {
                        entries: HashMap::with_hasher(self.units.hasher().clone()),
                        bytes: 0,
                    });
                    let before = membership.bytes;
                    membership
                        .entries
                        .entry(key)
                        .and_modify(|spans| spans.extend(lo, hi))
                        .or_insert_with(|| PageSpans::new(lo, hi));
                    membership.bytes =
                        before.max(table_bytes::<(K, PageSpans)>(membership.entries.capacity()));
                    self.allocation_bytes += membership.bytes - before;
                    self.coverage.cover(page, lo, hi);
                }
            }
        }
        self.allocation_bytes += (spans.capacity() * std::mem::size_of::<(u64, u32)>()) as u64;
        self.units.insert(key, spans);
        self.units_bytes = self
            .units_bytes
            .max(table_bytes::<(K, Vec<(u64, u32)>)>(self.units.capacity()));
        self.pages_bytes = self
            .pages_bytes
            .max(table_bytes::<(u64, PageMembership<K, S>)>(
                self.pages.capacity(),
            ));
    }

    fn remove(&mut self, key: &K) -> Option<Vec<(u64, u32)>> {
        let removed = self.units.remove(key);
        if let Some(spans) = &removed {
            self.allocation_bytes -= (spans.capacity() * std::mem::size_of::<(u64, u32)>()) as u64;
            // Remove every reference before dropping membership: repeated and
            // overlapping spans of one unit must each decrement their counts.
            for &(start, len) in spans {
                if len != 0 {
                    for page in span_pages(start, len) {
                        let base = page << crate::memory::CODE_PAGE_BITS;
                        let lo = start.saturating_sub(base) as usize;
                        let hi = start
                            .saturating_add(u64::from(len))
                            .saturating_sub(base)
                            .min(4096) as usize;
                        self.coverage.uncover(page, lo, hi);
                    }
                }
            }
            for &(start, len) in spans {
                if len != 0 {
                    for page in span_pages(start, len) {
                        if let Some(membership) = self.pages.get_mut(&page) {
                            membership.entries.remove(key);
                            if membership.entries.is_empty() {
                                self.allocation_bytes -= membership.bytes;
                                self.pages.remove(&page);
                                self.coverage.remove_page(page);
                            }
                        }
                    }
                }
            }
            if self.units.is_empty() {
                self.units = HashMap::with_hasher(self.units.hasher().clone());
                self.pages = HashMap::with_hasher(self.pages.hasher().clone());
                self.units_bytes = 0;
                self.pages_bytes = 0;
            }
        }
        removed
    }

    // Large sparse flushes use the page index instead of walking address holes.
    // Ordinary writes touch one or two pages, and do no hashing or allocation.
    fn coverage_overlap(&self, lo: u64, hi: u64) -> (bool, bool) {
        if lo >= hi {
            return (false, false);
        }
        let first = lo >> crate::memory::CODE_PAGE_BITS;
        let last = (hi - 1) >> crate::memory::CODE_PAGE_BITS;
        if last - first > 1 {
            return (true, true);
        }
        let mut on_page = false;
        for page in first..=last {
            if let Some(bits) = self.coverage.page(page) {
                on_page = true;
                let base = page << crate::memory::CODE_PAGE_BITS;
                let start = lo.saturating_sub(base) as usize;
                let end = hi.saturating_sub(base).min(4096) as usize;
                // Most scalar stores query one coverage word. Avoid constructing
                // a bounded iterator and the general per-word mask for that case.
                let first_word = start / 64;
                let last_word = (end - 1) / 64;
                if first_word == last_word {
                    let mask = (u64::MAX << (start & 63)) & (u64::MAX >> (63 - ((end - 1) & 63)));
                    if bits[first_word] & mask != 0 {
                        return (true, true);
                    }
                } else {
                    for (word, value) in bits
                        .iter()
                        .enumerate()
                        .take((end - 1) / 64 + 1)
                        .skip(start / 64)
                    {
                        if value & page_word_mask(word, start, end) != 0 {
                            return (true, true);
                        }
                    }
                }
            }
        }
        (false, on_page)
    }

    fn has_units(&self, lo: u64, hi: u64) -> bool {
        if lo >= hi || self.units.is_empty() {
            return false;
        }
        let first = lo >> crate::memory::CODE_PAGE_BITS;
        let last = (hi - 1) >> crate::memory::CODE_PAGE_BITS;
        if last - first < self.pages.len() as u64 {
            (first..=last).any(|page| self.pages.contains_key(&page))
        } else {
            self.pages
                .keys()
                .any(|page| first <= *page && *page <= last)
        }
    }

    fn victims(&self, lo: u64, hi: u64) -> Vec<K> {
        let mut keys = Vec::new();
        self.victims_into(lo, hi, &mut keys);
        keys
    }

    /// [`Self::victims`], appended to `keys`.
    fn victims_into(&self, lo: u64, hi: u64, keys: &mut Vec<K>) {
        if lo >= hi || self.units.is_empty() {
            return;
        }
        let first = lo >> crate::memory::CODE_PAGE_BITS;
        let last = (hi - 1) >> crate::memory::CODE_PAGE_BITS;
        // Single-page scans cannot encounter the same unit twice. Initialize
        // the de-duplication set only when a multi-page scan finds a victim.
        let mut seen = None;
        let mut collect = |page: u64, entries: &HashMap<K, PageSpans, S>| {
            let base = page << crate::memory::CODE_PAGE_BITS;
            let start = lo.saturating_sub(base);
            let end = hi.saturating_sub(base).min(4096);
            for (key, spans) in entries {
                if spans.lo() as u64 >= end || start >= spans.hi() as u64 {
                    continue;
                }
                if spans.0 & (1 << 26) != 0
                    && !self.units[key].iter().any(|&(start, len)| {
                        start < hi && lo < start.saturating_add(u64::from(len)) && len != 0
                    })
                {
                    continue;
                }
                if first == last {
                    keys.push(*key);
                    continue;
                }
                if seen.get_or_insert_with(HashSet::new).insert(*key) {
                    keys.push(*key);
                }
            }
        };
        // Whole-cache/unmap requests can cover a sparse 64-bit address space.
        if last - first < self.pages.len() as u64 {
            for page in first..=last {
                if let Some(entries) = self.pages.get(&page) {
                    collect(page, &entries.entries);
                }
            }
        } else {
            for (&page, entries) in &self.pages {
                if first <= page && page <= last {
                    collect(page, &entries.entries);
                }
            }
        }
    }
}

/// Shared translation cache. Cloned-out on `get` so no lock guard is held
/// across block execution (which may mutate memory -> SMC invalidation) (§9.2).
// Optimization row: shared translation cache.
pub struct TranslationCache {
    memory_counts: [AtomicU64; 4],
    coverage_bytes: AtomicU64,
    invalidation_calls: AtomicU64,
    invalidation_blocks_dropped: AtomicU64,
    tier_bg_submitted: AtomicU64,
    tier_bg_completed: AtomicU64,
    tier_bg_duplicates_skipped: AtomicU64,
    tier_bg_rejected_generation: AtomicU64,
    tier_bg_rejected_compile_failed: AtomicU64,
    tier_bg_failed_descriptor_limit: AtomicU64,
    tier_bg_failed_code_space: AtomicU64,
    tier_bg_failed_other_backend: AtomicU64,
    tier_bg_interpreter_only: AtomicU64,
    tier_bg_interpreter_only_skipped: AtomicU64,
    tier_bg_superseded: AtomicU64,

    // §17.4: keyed by BlockKey { guest_addr, mode } — the same bytes lift differently
    // per decode mode, so translations never alias across modes.
    map: DispatchMap,
    // Guest byte spans of each cached unit, keyed by its `BlockKey`. A single
    // block has one `(start, len)`; a superblock (M5-T3) has one per sub-block,
    // possibly non-contiguous. A write overlapping ANY span drops the whole unit
    // (§10) — SMC is address-scoped, so `invalidate_overlapping` matches spans by
    // address across every mode. Kept in lockstep with `map`.
    spans: RwLock<SpanIndex>,
    #[cfg(feature = "test-hooks")]
    live_images: std::sync::OnceLock<Arc<AtomicU64>>,
    // Dispatcher stats (§12 M3): a miss means the block had to be lifted. `Relaxed`
    // — these are counters, not synchronization.
    hits: AtomicU64,
    misses: AtomicU64,
    // Block-chaining "fires" counter (§12 M5, testing.md §8.2): a chained transfer
    // took the direct link-slot path instead of a cache lookup.
    chained: AtomicU64,
    // Superblocks compiled as multi-block regions (§12 M5-T3, testing.md §8.2).
    regions: AtomicU64,
    // Invalidation epoch (fast dispatch R1): bumped on every
    // `invalidate_overlapping` that drops a unit. Vcpu-local predictor state
    // (fast-resolve array, return ring) snapshots this in the dispatcher outer loop
    // and flushes when it changes — the coherence channel for state that cannot be
    // reached by the backend's `invalidate_links` (esp. cross-thread invalidation).
    lifetime: RwLock<Arc<crate::code_lifetime::CodeLifetime>>,
    previous_lifetimes: Mutex<Vec<Arc<crate::code_lifetime::CodeLifetime>>>,
    // Every invalidation cancels source reads still in flight, even if no cached
    // span overlaps. Keep this separate so data writes preserve dispatch predictors.
    publication_generation: AtomicU64,
    // Drained writes absorbed by live instruction fields (xj-to9.46). They
    // advance `publication_generation()` but not `proof_generation()`.
    absorbed: AtomicU64,
    // The bytes behind recent generation advances, so private proof maps can
    // drop only the proofs a write overlapped (xj-to9.45). Drained writes are
    // recorded once a private proof exists (`private_sources`); any other
    // advance leaves a gap, which drops every private proof.
    written_log: Mutex<WrittenLog>,
    private_sources: std::sync::atomic::AtomicBool,
    // Policy/configuration changes also advance the dispatch epoch without
    // victims; source publication is always canceled independently.
    pub(crate) invalidate_pending_fetches: bool,
    // IBTC "fires" counter: descriptors published (§12 M5-style stat).
    ibtc_filled: AtomicU64,
    // Per-block execution counts for hotness-gated tier-up (FD tiering): a block
    // starts interpreted and is JIT-compiled only after it runs `tier_up_after`
    // times. Keyed by entry address; dropped alongside the block on invalidation.
    hotness: RwLock<HashMap<BlockKey, AtomicU32>>,
    // Cached region-candidacy decision per hot entry pc: `true` = this pc is
    // a multi-block loop that should tier up to a region at T2, `false` = tier the
    // single block at T1. Decided once (one `lift_region`) when a block first crosses
    // T1, so the dispatcher doesn't re-lift every dispatch while a loop warms toward T2.
    // Perf-only (both tiers are correct); a stale entry after SMC just re-decides on the
    // fresh block. Keyed by entry address.
    region_decision: RwLock<HashMap<BlockKey, bool>>,
    // Background tier-up "fires" counters: a completion published into the cache, or
    // rejected (epoch moved / block gone) at publish time.
    tier_bg_published: AtomicU64,
    tier_up_latency_ns: AtomicU64,
    tier_up_latency_count: AtomicU64,
    tier_bg_rejected: AtomicU64,
    // Compiled Machine units (decision-30 §2; exception E3: no shared
    // interpreted entry), their in-flight requests by id, a count of their
    // publications, which a vCPU waiting for one compares, and of requests.
    machine: std::sync::OnceLock<Box<MachineCache>>,
    // Interpreted blocks dropped by a code write while nothing else held
    // them, by key, their op lists emptied, for the next lift to refill
    // (`take_recycled_block`, xj-to9.71). A leaf lock.
    // Optimization row: recycled blocks.
    recycled: Mutex<Vec<(BlockKey, Arc<IrBlock>)>>,
}

/// Interpreted blocks [`TranslationCache`] keeps for reuse, and the op
/// capacity above which a block's list is freed instead.
const RECYCLED_BLOCKS: usize = 8;
const RECYCLED_OPS: usize = 64;
/// Dropped single-span lists, and victim keys, kept between invalidations.
const SPARE_SPANS: usize = 8;
const VICTIMS_RETAINED: usize = 64;

// A page tag takes one relaxed load on an eligible compiling lift. Collisions
// forget history rather than accepting a different page. Losing history costs
// an ordinary compilation; byte comparison and source generations grant entry.
const REWRITE_HISTORY: usize = 1 << 14;
pub(crate) const MACHINE_SUSPECT_CAP: usize = 4096;
// Optimization row: rewrite history.
struct RewriteHistory([AtomicU64; REWRITE_HISTORY]);
impl Default for RewriteHistory {
    fn default() -> Self {
        Self([const { AtomicU64::new(0) }; REWRITE_HISTORY])
    }
}
impl RewriteHistory {
    fn slot(page: u64) -> usize {
        ((page ^ (page >> 14)) as usize) & (REWRITE_HISTORY - 1)
    }
    fn contains(&self, physical: u64) -> bool {
        let page = physical >> 12;
        self.0[Self::slot(page)].load(Ordering::Relaxed) == page + 1
    }
    #[cold]
    fn record(&self, physical: u64) {
        let page = physical >> 12;
        self.0[Self::slot(page)].store(page + 1, Ordering::Relaxed);
    }
    #[cold]
    fn forget(&self, lo: u64, hi: u64) {
        if lo >= hi {
            return;
        }
        let first = lo >> 12;
        let last = (hi - 1) >> 12;
        if last - first < REWRITE_HISTORY as u64 {
            for page in first..=last {
                let slot = &self.0[Self::slot(page)];
                let _ = slot.compare_exchange(page + 1, 0, Ordering::Relaxed, Ordering::Relaxed);
            }
            return;
        }
        for slot in &self.0 {
            let tag = slot.load(Ordering::Relaxed);
            if tag != 0 && ((tag - 1) << 12) < hi && lo < ((tag - 1) << 12).saturating_add(4096) {
                slot.store(0, Ordering::Relaxed);
            }
        }
    }
}

/// The compiled Machine units' share of the cache, out of line so that the
/// Application fields keep their layout.
#[derive(Default)]
struct MachineCache {
    rewrites: std::sync::OnceLock<Box<RewriteHistory>>,
    map: RwLock<MachineMap<MachineUnit>>,
    requests: Mutex<HashMap<u64, MachineBlockKey, MachineHasher>>,
    published: AtomicU64,
    inflight: AtomicU64,
    #[cfg(feature = "test-hooks")]
    revalidation_lookups: AtomicU64,
    #[cfg(feature = "test-hooks")]
    retired_diagnostics: Mutex<MachineMap<&'static str>>,
}

// Generation advances a `WrittenLog` retains: far more than one vCPU's
// resolves see between two of its own, bounded for a guest that stores into
// its code on every instruction.
const WRITTEN_LOG: usize = 256;

/// The generation each recorded advance led to and the bytes it wrote, in
/// generation order. An advance missing here wrote unknown bytes.
// Optimization row: written log.
#[derive(Default)]
struct WrittenLog {
    ranges: std::collections::VecDeque<(u64, u64, u64)>,
    // Every advance's generation, bytes and kind (`advance_kind`), for the
    // relift diagnostics (xj-to9.53).
    #[cfg(feature = "test-hooks")]
    kinds: std::collections::VecDeque<(u64, u64, u64, u8)>,
}

/// The kind of a publication-generation advance, for the relift diagnostics
/// (xj-to9.53, `vm/legacy/diag.rs`). An unrecorded advance is a
/// `Invalidate` unless the advancing call tags it (`Tag`).
#[cfg(feature = "test-hooks")]
pub(crate) mod advance_kind {
    use std::cell::Cell;
    pub(crate) const STORE: u8 = 0;
    pub(crate) const PROMOTION: u8 = 1;
    pub(crate) const INVALIDATE: u8 = 2;
    pub(crate) const UNRECORDED_DRAIN: u8 = 3;
    pub(crate) const CHILD: u8 = 4;
    pub(crate) const RESET: u8 = 5;
    // Advances retained for the diagnostics.
    pub(super) const RETAINED: usize = 4096;
    thread_local! {
        pub(super) static TAG: Cell<Option<u8>> = const { Cell::new(None) };
    }
    /// Tags this thread's advances until dropped.
    pub(super) struct Tag;
    impl Tag {
        pub(super) fn new(kind: u8) -> Self {
            TAG.with(|t| t.set(Some(kind)));
            Self
        }
    }
    impl Drop for Tag {
        fn drop(&mut self) {
            TAG.with(|t| t.set(None));
        }
    }
}

impl TranslationCache {
    #[cfg(test)]
    pub(crate) fn poison_for_child_test(&self) {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _spans = self.spans.write().unwrap();
            let _map = self.map.write();
            panic!("poison parent translation cache");
        }));
        assert!(result.is_err());
        assert!(self.map.is_poisoned() && self.spans.is_poisoned());
    }

    fn account_replace(
        &self,
        old: Option<&CachedBlock>,
        old_spans: usize,
        new: Option<&CachedBlock>,
        new_spans: usize,
    ) -> bool {
        if !self.code_lifetime().replace(old, new) {
            return false;
        }
        self.account_memory_replace(old, old_spans, new, new_spans);
        true
    }

    fn account_memory_replace(
        &self,
        old: Option<&CachedBlock>,
        old_spans: usize,
        new: Option<&CachedBlock>,
        new_spans: usize,
    ) {
        fn values(block: Option<&CachedBlock>, spans: usize) -> [u64; 4] {
            match block {
                Some(CachedBlock::Interpreted(ir)) => [1, 0, 0, ir_weight(ir)],
                Some(CachedBlock::Compiled { .. }) if spans > 1 => [0, 0, 1, 0],
                Some(CachedBlock::Compiled { .. }) => [0, 1, 0, 0],
                None => [0; 4],
            }
        }
        for ((counter, old), new) in self
            .memory_counts
            .iter()
            .zip(values(old, old_spans))
            .zip(values(new, new_spans))
        {
            if new > old {
                counter.fetch_add(new - old, Ordering::Relaxed);
            } else if old > new {
                counter.fetch_sub(old - new, Ordering::Relaxed);
            }
        }
    }

    /// Allocation diagnostics without walking or locking the cache.
    pub fn memory_stats(&self) -> crate::CacheMemoryStats {
        let [interpreted_entries, compiled_entries, region_entries, interpreted_ir_bytes] =
            std::array::from_fn(|i| self.memory_counts[i].load(Ordering::Relaxed));
        crate::CacheMemoryStats {
            interpreted_entries,
            compiled_entries,
            region_entries,
            interpreted_ir_bytes,
            coverage_index_bytes: self.coverage_bytes.load(Ordering::Relaxed),
            invalidation_calls: self.invalidation_calls.load(Ordering::Relaxed),
            invalidation_blocks_dropped: self.invalidation_blocks_dropped.load(Ordering::Relaxed),
            tier_bg_submitted: self.tier_bg_submitted.load(Ordering::Relaxed),
            tier_bg_completed: self.tier_bg_completed.load(Ordering::Relaxed),
            tier_bg_duplicates_skipped: self.tier_bg_duplicates_skipped.load(Ordering::Relaxed),
            tier_bg_rejected_generation: self.tier_bg_rejected_generation.load(Ordering::Relaxed),
            tier_bg_rejected_compile_failed: self
                .tier_bg_rejected_compile_failed
                .load(Ordering::Relaxed),
            tier_bg_failed_descriptor_limit: self
                .tier_bg_failed_descriptor_limit
                .load(Ordering::Relaxed),
            tier_bg_failed_code_space: self.tier_bg_failed_code_space.load(Ordering::Relaxed),
            tier_bg_failed_other_backend: self.tier_bg_failed_other_backend.load(Ordering::Relaxed),
            tier_bg_interpreter_only: self.tier_bg_interpreter_only.load(Ordering::Relaxed),
            tier_bg_interpreter_only_skipped: self
                .tier_bg_interpreter_only_skipped
                .load(Ordering::Relaxed),
            tier_bg_superseded: self.tier_bg_superseded.load(Ordering::Relaxed),
            tier_bg_published: self.tier_bg_published(),
            tier_bg_rejected: self.tier_bg_rejected(),
        }
    }

    pub fn new() -> Self {
        Self {
            memory_counts: std::array::from_fn(|_| AtomicU64::new(0)),
            coverage_bytes: AtomicU64::new(0),
            invalidation_calls: AtomicU64::new(0),
            invalidation_blocks_dropped: AtomicU64::new(0),
            tier_bg_submitted: AtomicU64::new(0),
            tier_bg_completed: AtomicU64::new(0),
            tier_bg_duplicates_skipped: AtomicU64::new(0),
            tier_bg_rejected_generation: AtomicU64::new(0),
            tier_bg_rejected_compile_failed: AtomicU64::new(0),
            tier_bg_failed_descriptor_limit: AtomicU64::new(0),
            tier_bg_failed_code_space: AtomicU64::new(0),
            tier_bg_failed_other_backend: AtomicU64::new(0),
            tier_bg_interpreter_only: AtomicU64::new(0),
            tier_bg_interpreter_only_skipped: AtomicU64::new(0),
            tier_bg_superseded: AtomicU64::new(0),

            map: DispatchMap::new(),
            spans: RwLock::new(SpanIndex::default()),
            #[cfg(feature = "test-hooks")]
            live_images: std::sync::OnceLock::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            chained: AtomicU64::new(0),
            regions: AtomicU64::new(0),
            lifetime: RwLock::default(),
            previous_lifetimes: Mutex::default(),
            publication_generation: AtomicU64::new(0),
            absorbed: AtomicU64::new(0),
            written_log: Mutex::default(),
            private_sources: std::sync::atomic::AtomicBool::new(false),
            invalidate_pending_fetches: false,
            ibtc_filled: AtomicU64::new(0),
            hotness: RwLock::new(HashMap::new()),
            region_decision: RwLock::new(HashMap::new()),
            tier_bg_published: AtomicU64::new(0),
            tier_up_latency_ns: AtomicU64::new(0),
            tier_up_latency_count: AtomicU64::new(0),
            tier_bg_rejected: AtomicU64::new(0),
            machine: std::sync::OnceLock::new(),
            recycled: Mutex::new(Vec::new()),
        }
    }

    /// An interpreted block a code write dropped (xj-to9.71), not shared and
    /// with an empty op list of retained capacity, for a lift to refill:
    /// `key`'s own when kept, whose list fits a relift of the same shape.
    pub(crate) fn take_recycled_block(&self, key: BlockKey) -> Option<Arc<IrBlock>> {
        let mut recycled = self.recycled.lock().unwrap();
        let at = recycled.iter().rposition(|(kept, _)| *kept == key);
        let at = at.or_else(|| recycled.len().checked_sub(1))?;
        Some(recycled.swap_remove(at).1)
    }

    // A dropped unit nothing else holds keeps its allocations for the next
    // lift: no shared copy can observe the emptied op list.
    fn recycle(&self, key: BlockKey, block: CachedBlock) {
        let CachedBlock::Interpreted(mut ir) = block else {
            return;
        };
        let Some(inner) = Arc::get_mut(&mut ir) else {
            return;
        };
        if inner.ops.capacity() > RECYCLED_OPS {
            return;
        }
        inner.ops.clear();
        let mut recycled = self.recycled.lock().unwrap();
        if recycled.len() < RECYCLED_BLOCKS {
            recycled.push((key, ir));
        }
    }

    /// Increment a block's execution count and return the new value (FD tiering).
    /// Called on each dispatch of an interpreted block; when it reaches the Vm's
    /// `tier_up_after` the block is JIT-compiled. The count is an `AtomicU32`, so once
    /// a block's entry exists the bump takes only a **read** lock — concurrent vcpus
    /// running the same pre-hot block no longer serialize on a write lock. Only the
    /// first sight of a block takes the write lock to insert the counter.
    pub fn bump_hotness(&self, key: BlockKey) -> u32 {
        if let Some(c) = self.hotness.read().unwrap().get(&key) {
            return c.fetch_add(1, Ordering::Relaxed) + 1;
        }
        self.hotness
            .write()
            .unwrap()
            .entry(key)
            .or_insert_with(|| AtomicU32::new(0))
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }

    /// The cached region-candidacy decision for `key`, or `None` if this block hasn't
    /// been decided yet. Read on the hot path while a loop warms; a `read` lock.
    pub fn region_decision(&self, key: BlockKey) -> Option<bool> {
        self.region_decision.read().unwrap().get(&key).copied()
    }

    /// Record `key`'s region-candidacy decision — done once, when the block first
    /// crosses T1, so the dispatcher never re-lifts to re-decide.
    pub fn set_region_decision(&self, key: BlockKey, candidate: bool) {
        self.region_decision.write().unwrap().insert(key, candidate);
    }

    /// Replace a cached block's materialization (interpreted → compiled), retaining
    /// its span and dropping its hotness counter. `since_generation` must be read
    /// from [`Self::publication_generation`] before fetching source bytes or IR.
    /// Returns `false` without changes if an invalidation has intervened; the
    /// caller must re-lift rather than resurrect a stale translation. Tracked
    /// entries must also name a live generation in this cache's lifetime domain.
    #[must_use]
    pub fn upgrade(
        &self,
        key: BlockKey,
        block: CachedBlock,
        span: (u64, u32),
        since_generation: u64,
    ) -> bool {
        // Lock order matches `invalidate_overlapping` (spans → publication →
        // shards → lifetime registry). The spans lock keeps the generation check and
        // publication atomic with respect to invalidation.
        let mut spans = self.spans.write().unwrap();
        let mut map = self.map.write();
        if self.publication_generation() != since_generation {
            self.code_lifetime().discard(&block);
            return false;
        }
        if !self.account_replace(
            map.get(&key),
            spans
                .cached
                .units
                .get(&key)
                .map_or(0, |sources| sources.len()),
            Some(&block),
            1,
        ) {
            return false;
        }
        spans.insert(key, vec![span]);
        self.coverage_bytes
            .store(spans.coverage_bytes(), Ordering::Relaxed);
        map.insert(key, block);
        self.hotness.write().unwrap().remove(&key);
        true
    }

    /// Publish a background-compiled unit with one source span per sub-block.
    /// Uses [`Self::upgrade`]'s generation check and hotness removal, re-tagging
    /// every span's pages via `on_mark` under the spans lock. Returns `false`
    /// without changes if invalidation advanced `since_generation`.
    #[must_use]
    pub fn upgrade_region(
        &self,
        key: BlockKey,
        block: CachedBlock,
        spans: Vec<(u64, u32)>,
        since_generation: u64,
        on_mark: impl FnOnce(&[(u64, u32)]),
    ) -> bool {
        let mut sp = self.spans.write().unwrap();
        let mut mp = self.map.write();
        if self.publication_generation() != since_generation {
            self.code_lifetime().discard(&block);
            return false;
        }
        on_mark(&spans);
        if !self.account_replace(
            mp.get(&key),
            sp.cached.units.get(&key).map_or(0, |sources| sources.len()),
            Some(&block),
            spans.len(),
        ) {
            return false;
        }
        mp.insert(key, block);
        sp.insert(key, spans);
        self.coverage_bytes
            .store(sp.coverage_bytes(), Ordering::Relaxed);
        self.hotness.write().unwrap().remove(&key);
        true
    }

    /// IBTC descriptors published (the R4 "fires" counter).
    pub fn ibtc_filled(&self) -> u64 {
        self.ibtc_filled.load(Ordering::Relaxed)
    }

    /// Publish something only if the invalidation epoch has not moved since it was
    /// resolved (R1). Returns `false` without publishing if it has. Link slots have
    /// their own publications below, under the same rules: the registry indexes them
    /// by their target.
    ///
    /// The window this closes: a vcpu resolves an address to a compiled entry, and
    /// between the resolve returning and the slot store another vcpu drops that
    /// translation and clears every slot. The store then republishes the pointer INTO A
    /// SLOT THAT WAS JUST CLEARED, and the resolving side jumps to it. Keeping the code
    /// bytes allocated stops that being a use-after-free; it does not stop it being a
    /// translation of code the guest has since rewritten.
    ///
    /// Checking the epoch before the store would not be enough — the invalidation could
    /// land in between. The publish happens while HOLDING the locks `invalidate_overlapping`
    /// takes, in the same order (spans → publication), so the two serialize.
    /// Map mutations then acquire the shards in index order; slot-only publication
    /// never acquires shard locks. Readers acquire just one shard and never the gate.
    /// [`upgrade`](Self::upgrade) uses the same order for map mutations.
    ///
    /// The lifetime registry serializes the store with retirement in other caches
    /// sharing this backend. The closure must not reenter the engine.
    ///
    /// Cost is a write-lock pair and registry mutex per slot fill: a direct
    /// edge fills once and is then followed with no dispatcher involvement at all, and
    /// IBTC refills stop at `IBTC_MEGAMORPHIC_CAP`.
    #[must_use]
    pub fn publish_if_current(&self, since_epoch: u64, publish: impl FnOnce()) -> bool {
        let _spans = self.spans.write().unwrap();
        let _publication = self.map.publication();
        self.code_lifetime()
            .publish_if_current(since_epoch, publish)
    }

    /// Publish a direct edge's link slot. Validates the target generation under the
    /// retirement lock before exposing it: a current epoch alone cannot validate a
    /// private prediction obtained before that epoch.
    ///
    /// # Safety
    /// `slot` is the address of an `AtomicU64` that is live whenever `since_epoch`
    /// is current.
    #[must_use]
    pub(crate) unsafe fn publish_link_if_current(
        &self,
        since_epoch: u64,
        entry: CompiledPtr,
        slot: u64,
    ) -> bool {
        let _spans = self.spans.write().unwrap();
        let _publication = self.map.publication();
        // SAFETY: the caller's.
        unsafe {
            self.code_lifetime()
                .publish_link_if_current(since_epoch, entry, slot)
        }
    }

    /// [`Self::publish_link_if_current`] for an indirect site (R4): a new immutable
    /// `{target, entry}` descriptor, whose address the compiled code loads. It is
    /// never mutated (a new target gets a new descriptor); execution grace after the
    /// slot is cleared protects every reader before reclamation. The pointer is
    /// stored with **`Release`**: the two field writes happen-before it becomes
    /// visible, pairing with the reader's address dependency (release/consume). A
    /// `Relaxed` publish would let a weakly-ordered host expose the pointer before
    /// the `{target, entry}` fields — a torn payload, not just a torn scalar.
    ///
    /// # Safety
    /// As [`Self::publish_link_if_current`].
    #[must_use]
    pub(crate) unsafe fn publish_ibtc_if_current(
        &self,
        since_epoch: u64,
        entry: CompiledPtr,
        target: u64,
        slot: u64,
    ) -> bool {
        let _spans = self.spans.write().unwrap();
        let _publication = self.map.publication();
        // SAFETY: the caller's.
        let published = unsafe {
            self.code_lifetime()
                .publish_ibtc_if_current(since_epoch, entry, target, slot)
        };
        if published {
            self.ibtc_filled.fetch_add(1, Ordering::Relaxed);
        }
        published
    }

    /// [`Self::publish_link_if_current`] for a Machine link slot: the target
    /// descriptor is registered only when the publication is allowed
    /// (decision-31 §2.4). `entry` is `key`'s unit as the filling turn
    /// resolved it, `lookup` the block that turn entered it for; the
    /// descriptor is made from the unit's record, which chooses the block
    /// the unit's chained DEFER must walk (`MachineUnit::target_ir`). Refused
    /// when `entry` is not `key`'s unit.
    ///
    /// # Safety
    /// As [`Self::publish_link_if_current`].
    pub(crate) unsafe fn publish_machine_target_if_current(
        &self,
        since_epoch: u64,
        key: &MachineBlockKey,
        entry: CompiledPtr,
        lookup: &Arc<IrBlock>,
        edge: crate::code_lifetime::MachineEdge,
        slot: u64,
    ) -> bool {
        // Exclusive, as every slot publication ([`Self::publish_if_current`]).
        #[allow(clippy::readonly_write_lock)]
        let spans = self.spans.write().unwrap();
        let (Some(_), Some(units)) = (&spans.machine, self.machine.get()) else {
            return false;
        };
        let target = match units.map.read().unwrap().get(key) {
            Some(unit)
                if unit.entry().0 == entry.0 && unit.entry().generation() == entry.generation() =>
            {
                crate::code_lifetime::MachineTarget::new(unit, lookup, edge)
            }
            _ => return false,
        };
        let _publication = self.map.publication();
        let entry = target.entry;
        // SAFETY: the caller's.
        unsafe {
            self.code_lifetime()
                .publish_machine_target_if_current(since_epoch, entry, target, slot)
        }
    }

    /// Execution and predictor lifetime shared with the compiling backend.
    pub fn code_lifetime(&self) -> Arc<crate::code_lifetime::CodeLifetime> {
        self.lifetime.read().unwrap().clone()
    }

    /// Rebind a closed cache at run entry, serialized with source publication.
    pub(crate) fn reconcile_code_lifetime(
        &self,
        next: Arc<crate::code_lifetime::CodeLifetime>,
        clear_page: impl Fn(u64),
    ) -> bool {
        let mut spans = self.spans.write().unwrap();
        let mut map = self.map.write();
        let mut lifetime = self.lifetime.write().unwrap();
        if lifetime.is_open() || !next.is_open() || Arc::ptr_eq(&lifetime, &next) {
            return false;
        }
        lifetime.remove_publications(map.values());
        if let Some(cache) = self.machine.get() {
            let mut machine = cache.map.write().unwrap();
            lifetime.remove_publications(machine.values().map(|unit| &unit.block));
            for (key, unit) in machine.iter() {
                #[cfg(feature = "test-hooks")]
                self.diagnose_retirement(*key, "lifetime");
                self.account_memory_replace(
                    Some(&unit.block),
                    spans
                        .machine
                        .as_ref()
                        .and_then(|machine| {
                            machine
                                .cached
                                .units
                                .get(key)
                                .or_else(|| machine.suspect.units.get(key))
                        })
                        .map_or(0, |sources| sources.len()),
                    None,
                    0,
                );
            }
            #[cfg(feature = "test-hooks")]
            if crate::churn::on() {
                crate::churn::note(crate::churn::Event::UnitsCleared(machine.len() as u64));
            }
            machine.clear();
            if let Some(history) = cache.rewrites.get() {
                history.forget(0, u64::MAX);
            }
            cache.requests.lock().unwrap().clear();
            cache.inflight.store(0, Ordering::Release);
        }
        if let Some(machine_spans) = &spans.machine {
            for page in machine_spans
                .cached
                .pages
                .keys()
                .chain(machine_spans.pending_sources.pages.keys())
                .chain(machine_spans.suspect.pages.keys())
            {
                clear_page(*page);
            }
        }
        for (key, block) in map.iter() {
            self.account_memory_replace(
                Some(block),
                spans
                    .cached
                    .units
                    .get(key)
                    .map_or(0, |sources| sources.len()),
                None,
                0,
            );
        }
        map.clear();
        for page in spans
            .cached
            .pages
            .keys()
            .chain(spans.pending_sources.pages.keys())
        {
            clear_page(*page);
        }
        let next_request = spans.next_request;
        *spans = SpanIndex {
            next_request,
            ..Default::default()
        };
        self.coverage_bytes.store(0, Ordering::Relaxed);
        self.hotness.write().unwrap().clear();
        self.region_decision.write().unwrap().clear();
        // Every source is dropped, as by a host write of every byte: no
        // record covers this advance.
        #[cfg(feature = "test-hooks")]
        let _tag = advance_kind::Tag::new(advance_kind::RESET);
        self.on::<false>(Event::HostWrite, 0, 0);
        // Closed domains can still own deferred teardown workers. Keep them
        // reachable so VM shutdown joins every replaced backend's workers.
        self.previous_lifetimes
            .lock()
            .unwrap()
            .push(std::mem::replace(&mut lifetime, next));
        true
    }

    pub(crate) fn join_reclamation_workers(&self) -> Result<(), crate::ShutdownError> {
        let mut result = self.code_lifetime().join_reclamation_workers();
        for lifetime in self.previous_lifetimes.lock().unwrap().iter() {
            if let Err(error) = lifetime.join_reclamation_workers() {
                result = Err(error);
            }
        }
        result
    }

    pub(crate) fn with_code_lifetime(
        lifetime: Option<Arc<crate::code_lifetime::CodeLifetime>>,
    ) -> Self {
        let mut cache = Self::new();
        *cache.lifetime.get_mut().unwrap() = lifetime.unwrap_or_default();
        cache
    }

    /// Current invalidation epoch (R1). Monotonic; bumped whenever
    /// `invalidate_overlapping` drops at least one unit, or invalidates an in-flight
    /// fetch under an installed fetch policy. A vcpu snapshots this and flushes its
    /// local predictor caches when the value changes.
    pub fn epoch(&self) -> u64 {
        self.code_lifetime().epoch()
    }

    /// The proof generation (xj-to9.46): every invalidation advances it but
    /// a drained store that only live instruction fields observe, on which
    /// no private proof or successor link depends (`absorb_written`). The
    /// write log (`written_since`), the private proof maps and the links
    /// (`vm/legacy/links.rs`) name it.
    #[inline(always)]
    pub(crate) fn proof_generation(&self) -> crate::vm::invalidation::SourceGeneration {
        crate::vm::invalidation::SourceGeneration::new(
            self.publication_generation.load(Ordering::Acquire),
        )
    }

    /// Source-publication generation. Snapshot before fetching source bytes or
    /// cached IR; insertion and upgrades check it under the spans lock. Every
    /// invalidation advances it, including writes with no overlapping cached unit.
    /// This does not flush vCPU dispatch predictors (see [`Self::epoch`]).
    pub fn publication_generation(&self) -> u64 {
        // Each counter only grows: a read between two absorbed writes is a
        // value the sum held, or one between them.
        let absorbed = self.absorbed.load(Ordering::Acquire);
        self.publication_generation
            .load(Ordering::Acquire)
            .wrapping_add(absorbed)
    }

    /// The source clock's invalidation entry point (xj-zw2.5,
    /// `vm::invalidation`): what `event` does to the source generation and
    /// its written log, with `[lo, hi)` the bytes it wrote, recorded for
    /// the private proof maps with `RECORD` and a gap there otherwise
    /// (`advance_publication`). Every event has an arm; only the arms of
    /// events whose clocks include `Clock::Source` advance it, which debug
    /// builds check. The units and pending sources the range overlaps the
    /// callers drop themselves, under the spans lock, before this advance
    /// (`invalidate_range`). With a constant event `on` folds to the one call
    /// of its arm.
    #[inline(always)]
    fn on<const RECORD: bool>(&self, event: Event, lo: u64, hi: u64) {
        let advanced = match event {
            // A code write, a mapping change and a promotion change the bytes
            // a proof may bake: every proof over `[lo, hi)` drops, or every
            // proof for a gap (`ProofMap::reconcile`).
            Event::CodeStore | Event::HostWrite | Event::Map | Event::Unmap | Event::Promotion => {
                self.advance_publication::<RECORD>(lo, hi);
                true
            }
            // A store a live field absorbs moves the publication generation
            // alone, cancelling in-flight shared lifts: every private proof
            // over it reads the field when it runs (`absorb_written`).
            Event::LivePatch => {
                self.absorbed.fetch_add(1, Ordering::Release);
                false
            }
            // A demotion advances nothing (xj-to9.139).
            Event::Demotion => false,
            // Translation and selection inputs: a proof's key or its pages
            // name them, and a run keeps its bytes.
            Event::Cr3Load
            | Event::Invlpg { .. }
            | Event::PagingControl
            | Event::Selection
            | Event::A20
            | Event::RunBoundary => false,
            // A unit's state and a proof map's own eviction change no byte.
            Event::UnitPublish
            | Event::UnitSuspend
            | Event::UnitRevive
            | Event::UnitRetire
            | Event::ProofEviction => false,
            // A reset's or restore's written bytes arrive as host writes
            // (`Memory::note_write`).
            Event::Restore => false,
        };
        debug_assert!(
            !advanced
                || crate::vm::invalidation::clocks(event)
                    .has(crate::vm::invalidation::Clock::Source),
            "{event:?} advanced the source clock its table entry omits"
        );
    }

    /// Test-only: [`Self::on`] of a recorded write, under the spans lock
    /// as every advance.
    #[cfg(feature = "test-hooks")]
    pub(crate) fn on_for_test(&self, event: Event, lo: u64, hi: u64) {
        let _spans = self.spans.read().unwrap();
        self.on::<true>(event, lo, hi);
    }

    // Advance the source generation for a write of `[lo, hi)`. `RECORD`
    // also records the bytes for `written_since`; an unrecorded advance is a
    // gap there. The log lock orders recorded advances with their records.
    //
    // Only `Vm::handle_smc`'s drain of byte stores records
    // (`invalidate_written_recorded`): its range is exactly the bytes that
    // changed, so a proof over other bytes stays valid. A drained store that
    // only live instruction fields observe does not advance it at all
    // (`absorb_written`): no private proof bakes those bytes. A live-field
    // promotion records its instruction's bytes (`advance_for_promotion`),
    // over which a proof may bake the field. Every other advance
    // must stay a gap, which makes every private proof revalidate: an
    // `invalidate_overlapping` for a mapping, protection, region-kind,
    // backing or fetch-policy change, or one an embedder issues after editing
    // what a fetch depends on, and a code-lifetime reset, invalidate for
    // reasons its range does not describe (fetch permits, region mappings,
    // retried device and descriptor-cache fetches); a child arena's pages are
    // reconciled after the fact (`invalidate_child_written`).
    #[inline(always)]
    fn advance_publication<const RECORD: bool>(&self, lo: u64, hi: u64) {
        #[cfg(feature = "test-hooks")]
        self.advance_publication_for_diag::<RECORD>(lo, hi);
        #[cfg(not(feature = "test-hooks"))]
        {
            if !RECORD {
                self.publication_generation.fetch_add(1, Ordering::Release);
                return;
            }
            let mut log = self.written_log.lock().unwrap();
            let generation = self.publication_generation.fetch_add(1, Ordering::Release) + 1;
            if log.ranges.len() == WRITTEN_LOG {
                log.ranges.pop_front();
            }
            log.ranges.push_back((generation, lo, hi));
        }
    }

    // `advance_publication`, also logging every advance's kind once a
    // private proof exists (`records_written`): only proof maps read the
    // kinds, and before then an unrecorded advance takes no lock and
    // allocates nothing, as without the feature.
    #[cfg(feature = "test-hooks")]
    fn advance_publication_for_diag<const RECORD: bool>(&self, lo: u64, hi: u64) {
        if !RECORD && !self.records_written() {
            self.publication_generation.fetch_add(1, Ordering::Release);
            return;
        }
        let mut log = self.written_log.lock().unwrap();
        let generation = self.publication_generation.fetch_add(1, Ordering::Release) + 1;
        if RECORD {
            if log.ranges.len() == WRITTEN_LOG {
                log.ranges.pop_front();
            }
            log.ranges.push_back((generation, lo, hi));
        }
        let default = if RECORD {
            advance_kind::STORE
        } else {
            advance_kind::INVALIDATE
        };
        let kind = advance_kind::TAG.with(|t| t.get()).unwrap_or(default);
        if log.kinds.len() == advance_kind::RETAINED {
            log.kinds.pop_front();
        }
        log.kinds.push_back((generation, lo, hi, kind));
    }

    /// The advances after `since` up to `until`: their bytes and kind
    /// (`advance_kind`), for the relift diagnostics. Older advances than
    /// the diagnostics retain are missing.
    #[cfg(feature = "test-hooks")]
    pub(crate) fn advances_for_diag(
        &self,
        since: SourceGeneration,
        until: SourceGeneration,
    ) -> Vec<(u64, u64, u8)> {
        let (since, until) = (since.get(), until.get());
        let log = self.written_log.lock().unwrap();
        log.kinds
            .iter()
            .filter(|&&(g, ..)| since < g && g <= until)
            .map(|&(_, lo, hi, kind)| (lo, hi, kind))
            .collect()
    }

    /// Whether drained writes should go through
    /// [`Self::invalidate_written_recorded`]: some private proof has existed.
    /// Never cleared. Clearing would be safe (a drain that skips the record
    /// is a gap, which only drops more) but needs a VM-wide count of live
    /// private registrations; once set, a drained write also takes the log
    /// lock.
    #[inline(always)]
    pub(crate) fn records_written(&self) -> bool {
        self.private_sources.load(Ordering::Relaxed)
    }

    /// The byte ranges `[lo, hi)` written by every source-generation advance
    /// after `since`, appended to `out`, and the generation they lead to.
    /// `false` when the record no longer covers every such advance (a reset,
    /// or more advances than it retains): the caller drops every proof made
    /// before that generation. A private proof map uses this to keep the
    /// proofs whose registered sources no write overlapped (xj-to9.45).
    pub(crate) fn written_since(
        &self,
        since: SourceGeneration,
        out: &mut Vec<(u64, u64)>,
    ) -> (SourceGeneration, bool) {
        let log = self.written_log.lock().unwrap();
        // Recorded advances hold this lock; an unrecorded one makes a gap.
        let now = self.proof_generation();
        let (since, wanted) = (since.get(), now.get().checked_sub(since.get()));
        let Some(wanted) = wanted else {
            return (now, false);
        };
        let first = log
            .ranges
            .partition_point(|&(generation, ..)| generation <= since);
        let recorded = &log.ranges.range(first..);
        if recorded.len() as u64 != wanted
            || recorded
                .clone()
                .next()
                .is_some_and(|&(g, ..)| g != since + 1)
        {
            return (now, false);
        }
        out.extend(recorded.clone().map(|&(_, lo, hi)| (lo, hi)));
        (now, true)
    }

    /// Heuristic input for retaining SMC-heavy Machine pages; never validates IR.
    pub(crate) fn invalidated_blocks(&self) -> u64 {
        self.invalidation_blocks_dropped.load(Ordering::Relaxed)
    }

    /// Look up a block, recording a hit (found) or miss (must lift).
    #[inline(always)]
    pub fn get(&self, key: BlockKey) -> Option<CachedBlock> {
        let found = self.get_for_dispatch(key, false);
        if found.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    // Keep lookup temporaries out of the compiled chaining loop's register set.
    #[inline(never)]
    pub(crate) fn get_for_dispatch(&self, key: BlockKey, accounted: bool) -> Option<CachedBlock> {
        // Snapshot before cloning: reconciliation must not validate an old
        // shard entry against a newly opened lifetime domain.
        let lifetime = self.code_lifetime();
        if accounted {
            return self.get_accounted_for_dispatch(key, lifetime);
        }
        self.map
            .get(&key)
            .filter(|block| !matches!(block, CachedBlock::Compiled { .. }) || lifetime.is_open())
    }

    // Keep the optional timing path outside the ordinary lookup's inline budget.
    #[cold]
    #[inline(never)]
    fn get_accounted_for_dispatch(
        &self,
        key: BlockKey,
        lifetime: Arc<crate::code_lifetime::CodeLifetime>,
    ) -> Option<CachedBlock> {
        self.map
            .get_accounted(&key)
            .filter(|block| !matches!(block, CachedBlock::Compiled { .. }) || lifetime.is_open())
    }

    pub(crate) fn add_dispatch_counts(&self, hits: u64, misses: u64) {
        if hits != 0 {
            self.hits.fetch_add(hits, Ordering::Relaxed);
        }
        if misses != 0 {
            self.misses.fetch_add(misses, Ordering::Relaxed);
        }
    }

    pub(crate) fn tier_up_time_stats(&self) -> (u64, u64) {
        (
            self.tier_up_latency_ns.load(Ordering::Relaxed),
            self.tier_up_latency_count.load(Ordering::Relaxed),
        )
    }

    /// Blocks served from the cache (no re-lift). Dispatcher activity is
    /// published at run return; direct `get` calls are counted immediately.
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Blocks that had to be lifted (distinct addresses, plus any re-lift after
    /// invalidation). Dispatcher activity is published at run return; direct
    /// `get` calls are counted immediately.
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Add `n` chained (link-slot) block transfers, once per `Vcpu::run` rather than
    /// once per transfer.
    ///
    /// Chaining is the engine's hottest event — a real game measured ~1,000,000 of
    /// them per frame against ~5,000 indirect-branch misses — so a shared
    /// `fetch_add` here is a locked RMW on a line every vcpu writes, on the hottest
    /// path there is. That is the same contention `Vcpu::fast_hits` already avoids by
    /// counting privately; this counter simply had not been given the same treatment.
    /// The vcpu accumulates in a plain `u64` and flushes once at the end of a run.
    pub fn add_chained(&self, n: u64) {
        if n != 0 {
            self.chained.fetch_add(n, Ordering::Relaxed);
        }
    }

    /// Chained transfers taken (the block-chaining "fires" counter, §12 M5),
    /// Application block links and Machine chain transfers (decision-31) alike.
    pub fn chained(&self) -> u64 {
        self.chained.load(Ordering::Relaxed)
    }

    /// Record a superblock (multi-block region) compilation.
    pub fn record_region(&self) {
        self.regions.fetch_add(1, Ordering::Relaxed);
    }

    /// Superblocks compiled as regions (M5-T3 "fires" counter).
    pub fn regions(&self) -> u64 {
        self.regions.load(Ordering::Relaxed)
    }

    /// The published compiled Machine unit of `key` (decision-30 §2), if any.
    /// A cold lookup: a vCPU caches the entry it finds.
    #[cfg(test)]
    pub(crate) fn machine_unit(
        &self,
        key: &MachineBlockKey,
        generation: SourceGeneration,
        image: &MachineLiftImage,
    ) -> Option<CompiledPtr> {
        let spans = self.spans.read().unwrap();
        if self.proof_generation() != generation || !image.valid_for(key, generation) {
            return None;
        }
        self.machine_unit_locked(&spans, key)
    }

    pub(crate) fn machine_key_present(&self, key: &MachineBlockKey) -> bool {
        self.machine
            .get()
            .is_some_and(|machine| machine.map.read().unwrap().contains_key(key))
    }

    pub(crate) fn machine_unit_from_proof(
        &self,
        key: &MachineBlockKey,
        generation: SourceGeneration,
        image: Option<&MachineLiftImage>,
    ) -> Option<CompiledPtr> {
        let spans = self.spans.read().unwrap();
        if self.proof_generation() != generation
            || image.is_some_and(|image| !image.valid_for(key, generation))
        {
            return None;
        }
        self.machine_unit_locked(&spans, key)
    }

    #[cfg(test)]
    fn registered_machine_unit(&self, key: &MachineBlockKey) -> Option<CompiledPtr> {
        self.machine_unit_locked(&self.spans.read().unwrap(), key)
    }

    fn machine_unit_locked(&self, spans: &SpanIndex, key: &MachineBlockKey) -> Option<CompiledPtr> {
        spans.machine.as_ref()?;
        let lifetime = self.code_lifetime();
        match self.machine.get()?.map.read().unwrap().get(key) {
            Some(unit) if unit.state == UnitState::Published && lifetime.is_open() => {
                Some(unit.entry())
            }
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn machine_capture_wanted(&self, physical: u64) -> bool {
        self.machine.get().is_some_and(|machine| {
            machine
                .rewrites
                .get()
                .is_some_and(|history| history.contains(physical))
        })
    }

    /// Isolated witnesses start after the first ordinary rewritten generation.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn remember_machine_rewrite_for_test(&self, physical: u64) {
        self.machine_cache()
            .rewrites
            .get_or_init(Box::default)
            .record(physical);
    }

    /// Takes the validated fetch buffer without a spans lock or byte copy.
    pub(crate) fn machine_lift_image(
        &self,
        key: MachineBlockKey,
        generation: SourceGeneration,
        bytes: Vec<u8>,
    ) -> Option<Arc<MachineLiftImage>> {
        if bytes.len() != key.guest_len as usize || bytes.len() > 4096 {
            #[cfg(feature = "test-hooks")]
            crate::churn::diagnostic("capture", "size-rejected");
            return None;
        }
        #[cfg(feature = "test-hooks")]
        let live = crate::churn::on().then(|| {
            let live = self.live_images.get_or_init(Arc::default);
            live.fetch_add(1, Ordering::Relaxed);
            crate::churn::diagnostic("capture", "recorded");
            live.clone()
        });
        Some(Arc::new(MachineLiftImage {
            key,
            generation,
            bytes,
            validated: AtomicU64::new(generation.get()),
            #[cfg(feature = "test-hooks")]
            live,
        }))
    }

    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn live_machine_images_for_test(&self) -> u64 {
        self.live_images
            .get()
            .map_or(0, |live| live.load(Ordering::Relaxed))
    }

    pub(crate) fn shared_machine_proof(
        &self,
        key: BlockKey,
        ir: &Arc<IrBlock>,
        generation: SourceGeneration,
    ) -> bool {
        let _spans = self.spans.read().unwrap();
        generation == self.proof_generation()
            && matches!(self.map.get(&key), Some(CachedBlock::Interpreted(known)) if Arc::ptr_eq(&known, ir))
    }

    pub(crate) fn shared_machine_image(
        &self,
        key: BlockKey,
        ir: &Arc<IrBlock>,
    ) -> Option<Arc<MachineLiftImage>> {
        let spans = self.spans.read().unwrap();
        let proof = spans.machine.as_ref()?.shared_images.get(&key)?;
        Arc::ptr_eq(&proof.ir, ir).then(|| {
            proof.image.reconcile(self.proof_generation());
            proof.image.clone()
        })
    }

    pub(crate) fn revalidate_machine_unit(
        &self,
        key: &MachineBlockKey,
        generation: SourceGeneration,
        ir: &IrBlock,
        image: Option<&Arc<MachineLiftImage>>,
        on_mark: impl FnOnce(&[(u64, u32)]),
    ) -> Option<CompiledPtr> {
        debug_assert_eq!(ir.guest_len, key.guest_len);
        #[cfg(feature = "test-hooks")]
        if crate::churn::on() {
            self.machine_cache()
                .revalidation_lookups
                .fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(feature = "test-hooks")]
        let _scope = crate::churn::Scope::enter("revalidation");
        let mut spans = self.spans.write().unwrap();
        #[cfg(feature = "test-hooks")]
        if crate::churn::on()
            && !spans
                .machine
                .as_ref()
                .is_some_and(|m| m.suspect.units.contains_key(key))
        {
            self.diagnose_no_suspect(key);
        }
        let machine = spans.machine.as_deref_mut()?;
        let mut map = self.machine.get()?.map.write().unwrap();
        if generation != self.proof_generation()
            || image.is_some_and(|image| image.validated() != generation)
        {
            #[cfg(feature = "test-hooks")]
            crate::churn::diagnostic("reactivate", "lookup-generation");
            return None;
        }
        let unit = map.get(key)?;
        let entry = unit.entry();
        if unit.is_suspect() {
            #[cfg(feature = "test-hooks")]
            Self::diagnose_comparison(machine, unit, key, generation, ir, image);
            let equal = image.is_some_and(|fresh| {
                fresh.valid_for(key, generation)
                    && unit.image.as_ref().is_some_and(|old| {
                        machine.suspect.units.get(key).is_some_and(|sources| {
                            sources.iter().all(|&(start, len)| {
                                let offset = (start - key.physical_pc) as usize;
                                let end = offset + len as usize;
                                old.get(offset..end)
                                    .zip(fresh.bytes.get(offset..end))
                                    .is_some_and(|(a, b)| a == b)
                            })
                        })
                    })
            });
            if equal {
                // Lift-window tags bridge capture to source-proof publication;
                // that proof still owns its tags (counted for private proofs).
                // Restore sticky ownership under the spans lock before entry,
                // as publish_machine does. No drain can interleave with the
                // comparison and tagging: a prior drain fails generation;
                // a later or queued store retains each dispatcher's entry-stop
                // notice under the existing source-publication protocol.
                on_mark(machine.suspect.units.get(key).unwrap());
            }
            if !equal || !self.code_lifetime().reactivate(entry) {
                #[cfg(feature = "test-hooks")]
                if equal {
                    crate::churn::diagnostic("reactivate", "lost-race");
                }
                self.retire_machine_unit(machine, &mut map, key);
                self.coverage_bytes
                    .store(spans.coverage_bytes(), Ordering::Relaxed);
                return None;
            }
            #[cfg(feature = "test-hooks")]
            crate::churn::diagnostic("reactivate", "success");
            machine.revive(*key, map.get_mut(key).unwrap());
            #[cfg(feature = "test-hooks")]
            if crate::churn::on() {
                crate::churn::note(crate::churn::Event::SuspectPressure(
                    machine.suspect.units.len() as u32,
                    MACHINE_SUSPECT_CAP as u32,
                ));
            }
            self.coverage_bytes
                .store(spans.coverage_bytes(), Ordering::Relaxed);
            #[cfg(feature = "test-hooks")]
            if crate::churn::on() {
                crate::churn::note(crate::churn::Event::UnitRevalidated(*key));
            }
            self.machine_cache()
                .published
                .fetch_add(1, Ordering::Release);
        }
        self.code_lifetime().is_open().then_some(entry)
    }

    fn retire_machine_unit(
        &self,
        machine: &mut MachineSpans,
        map: &mut MachineMap<MachineUnit>,
        key: &MachineBlockKey,
    ) {
        let lifetime = self.code_lifetime();
        let mut batch = lifetime.machine_drop_batch();
        self.retire_machine_unit_in_batch(machine, map, key, &mut batch, false);
    }

    fn retire_machine_unit_in_batch(
        &self,
        machine: &mut MachineSpans,
        map: &mut MachineMap<MachineUnit>,
        key: &MachineBlockKey,
        batch: &mut crate::code_lifetime::MachineDropBatch<'_>,
        defer_sources: bool,
    ) {
        #[cfg(feature = "test-hooks")]
        if crate::churn::on() {
            self.diagnose_retirement(*key, crate::churn::scope());
        }
        #[cfg(feature = "test-hooks")]
        if crate::churn::on() && machine.suspect.units.contains_key(key) {
            crate::churn::note(crate::churn::Event::UnitRetired(*key));
        }
        let unit = map.remove(key);
        let block = unit.as_ref().map(|unit| &unit.block);
        batch.remove_publications(block.into_iter());
        let source_count = machine.retire_sources(key, unit.as_ref(), defer_sources);
        self.account_memory_replace(block, source_count, None, 0);
        if let Some(unit) = unit {
            machine.discharge(unit.image, unit.live_ir);
        }
        machine.interpreter_only.remove(key);
        #[cfg(feature = "test-hooks")]
        if crate::churn::on() && !defer_sources {
            crate::churn::note(crate::churn::Event::SuspectPressure(
                machine.suspect.units.len() as u32,
                MACHINE_SUSPECT_CAP as u32,
            ));
        }
    }

    /// Inspect publication invariants atomically, rather than a count across
    /// keys: an interrupted turn may lift another entry or extent on the page.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn assert_machine_publications_for_test(&self) -> (usize, usize) {
        let spans = self.spans.read().unwrap();
        let Some(machine) = spans.machine.as_ref() else {
            return (0, 0);
        };
        let map = self.machine_cache().map.read().unwrap();
        let mut live = 0;
        for (key, unit) in map.iter() {
            assert!(matches!(unit.block, CachedBlock::Compiled { .. }));
            // There is one map value per complete key. It is indexed in exactly
            // one state, its record's; replacement and reactivation use this
            // same spans lock.
            let cached = machine.cached.units.contains_key(key);
            let suspect = machine.suspect.units.contains_key(key);
            assert_ne!(cached, suspect);
            assert_eq!(suspect, unit.is_suspect());
            live += usize::from(cached);
        }
        assert!(machine.suspect.units.len() <= MACHINE_SUSPECT_CAP);
        assert_eq!(machine.suspect_order.len(), machine.suspect.units.len());
        (live, machine.suspect.units.len())
    }

    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn machine_revalidation_lookups_for_test(&self) -> u64 {
        self.machine
            .get()
            .map_or(0, |m| m.revalidation_lookups.load(Ordering::Relaxed))
    }

    #[cfg(feature = "test-hooks")]
    fn diagnose_image_key(a: &MachineBlockKey, b: &MachineBlockKey) {
        for (different, field) in [
            (a.physical_pc != b.physical_pc, "physical"),
            (a.decode_ip != b.decode_ip, "decode-ip"),
            (a.guest_len != b.guest_len || a.icount != b.icount, "extent"),
            (a.model_semantics_id != b.model_semantics_id, "model"),
            (a.flags != b.flags, "flags"),
            (a.mxcsr_mode != b.mxcsr_mode, "fp-mode"),
            (a.code_segment != b.code_segment, "segment"),
        ] {
            if different {
                crate::churn::diagnostic("image/key", field);
            }
        }
    }
    #[cfg(feature = "test-hooks")]
    fn diagnose_retirement(&self, key: MachineBlockKey, reason: &'static str) {
        if !crate::churn::on() {
            return;
        }
        crate::churn::diagnostic("retired", reason);
        let mut retired = self.machine_cache().retired_diagnostics.lock().unwrap();
        if retired.len() >= 4096 {
            retired.clear();
        }
        retired.insert(key, reason);
    }
    #[cfg(feature = "test-hooks")]
    fn diagnose_no_suspect(&self, key: &MachineBlockKey) {
        if !crate::churn::on() {
            return;
        }
        crate::churn::diagnostic("reactivate", "no-suspect");
        if let Some(why) = self
            .machine_cache()
            .retired_diagnostics
            .lock()
            .unwrap()
            .get(key)
        {
            crate::churn::diagnostic("reactivate/already-retired", why);
        }
    }
    #[cfg(feature = "test-hooks")]
    fn diagnose_comparison(
        machine: &MachineSpans,
        unit: &MachineUnit,
        key: &MachineBlockKey,
        generation: SourceGeneration,
        ir: &IrBlock,
        image: Option<&Arc<MachineLiftImage>>,
    ) {
        use crate::churn::diagnostic;
        if !crate::churn::on() {
            return;
        }
        let Some(fresh) = image else {
            diagnostic("reactivate", "capture-missing");
            return;
        };
        if fresh.validated() != generation {
            diagnostic("reactivate", "capture-generation");
        }
        if fresh.key != *key {
            diagnostic("reactivate", "capture-key");
            Self::diagnose_image_key(&fresh.key, key);
        }
        let Some(old) = &unit.image else {
            diagnostic("reactivate", "unit-image-missing");
            return;
        };
        let sources = &machine.suspect.units[key];
        let mut fresh_sources = vec![(key.physical_pc, key.guest_len)];
        for op in &ir.ops {
            if let crate::IrOp::Legacy(crate::legacy::LegacyOp::LiveField { bus, bytes, .. }) = op {
                let (lo, hi) = (*bus, *bus + u64::from(*bytes));
                fresh_sources = fresh_sources
                    .into_iter()
                    .flat_map(|(start, len)| {
                        let end = start + u64::from(len);
                        let mut parts = Vec::new();
                        if hi <= start || end <= lo {
                            parts.push((start, len));
                        } else {
                            if start < lo {
                                parts.push((start, (lo - start) as u32));
                            }
                            if hi < end {
                                parts.push((hi, (end - hi) as u32));
                            }
                        }
                        parts
                    })
                    .collect();
            }
        }
        if *sources != fresh_sources {
            diagnostic("reactivate/observed", "live-field-set-differs");
        }
        for &(start, len) in sources {
            let offset = (start - key.physical_pc) as usize;
            let end = offset + len as usize;
            if let Some((a, b)) = old.get(offset..end).zip(fresh.bytes.get(offset..end)) {
                if let Some(at) = a.iter().zip(b).position(|(a, b)| a != b) {
                    diagnostic("reactivate", "bytes-differ");
                    crate::churn::note(crate::churn::Event::FirstDifference((offset + at) as u32));
                    return;
                }
            } else {
                diagnostic("reactivate", "bytes-differ");
                return;
            }
        }
    }

    /// The Machine share of the cache, allocated on first use (a Machine
    /// request).
    fn machine_cache(&self) -> &MachineCache {
        self.machine.get_or_init(Box::default)
    }

    /// Machine publications so far: a vCPU that requested a unit looks it up
    /// again only when this moves.
    #[inline(always)]
    pub(crate) fn machine_published(&self) -> u64 {
        self.machine
            .get()
            .map_or(0, |machine| machine.published.load(Ordering::Acquire))
    }

    /// Whether any Machine request is in flight: a turn drains the worker's
    /// results only then.
    #[inline(always)]
    pub(crate) fn machine_inflight(&self) -> bool {
        self.machine
            .get()
            .is_some_and(|machine| machine.inflight.load(Ordering::Acquire) != 0)
    }

    /// Claim a background slot for `key` and register its sources, under the
    /// proof generation the requesting proof was reconciled to (decision-27
    /// §2.4): an absorbed live-field store does not move it, any other code
    /// write does. Refused, with why, when the key is suppressed, a request
    /// is in flight, or the generation moved. `live_ir` is the block to
    /// compile when it reads a field live; the unit keeps it
    /// (`MachineUnit::target_ir`).
    pub(crate) fn begin_machine_tier_up(
        &self,
        key: MachineBlockKey,
        generation: SourceGeneration,
        source_spans: Vec<(u64, u32)>,
        image: Option<&Arc<MachineLiftImage>>,
        live_ir: Option<&Arc<IrBlock>>,
        on_mark: impl FnOnce(&[(u64, u32)]),
    ) -> Result<u64, Unclaimed> {
        let mut spans = self.spans.write().unwrap();
        if spans.machine_spans().interpreter_only.contains(&key) {
            self.tier_bg_interpreter_only_skipped
                .fetch_add(1, Ordering::Relaxed);
            return Err(Unclaimed::Suppressed);
        }
        if spans.machine_spans().pending.contains_key(&key) {
            self.tier_bg_duplicates_skipped
                .fetch_add(1, Ordering::Relaxed);
            return Err(Unclaimed::InFlight);
        }
        if self.proof_generation() != generation
            || image.is_some_and(|image| image.validated() != generation)
        {
            return Err(Unclaimed::Generation);
        }
        spans.next_request = spans
            .next_request
            .checked_add(1)
            .expect("tier-up request IDs exhausted");
        let id = spans.next_request;
        on_mark(&source_spans);
        let exact = image.filter(|image| image.generation <= generation && image.key == key);
        spans.machine_spans().pending.insert(
            key,
            MachineRequest {
                tier: PendingTierUp {
                    live_ir: live_ir.cloned(),
                    queued_at: crate::time_stats::enabled()
                        .then(crate::time_stats::MonotonicTime::now),
                    id,
                    cancelled: false,
                    generation: generation.get(),
                },
                image: exact.cloned(),
            },
        );
        spans
            .machine_spans()
            .pending_sources
            .insert(key, source_spans);
        let machine = spans.machine_spans();
        machine.charge(exact, live_ir);
        #[cfg(feature = "test-hooks")]
        if crate::churn::on() {
            let reason = match image {
                Some(image) if image.generation > generation => "generation-newer",
                Some(image) if image.key != key => {
                    Self::diagnose_image_key(&image.key, &key);
                    "extent-key-mismatch"
                }
                Some(_) => "attached",
                None => "history-skipped",
            };
            crate::churn::diagnostic("image/request", reason);
            if exact.is_some() {
                machine.missing_images.remove(&key);
            } else {
                machine.missing_images.insert(key, reason);
            }
        }
        self.coverage_bytes
            .store(spans.coverage_bytes(), Ordering::Relaxed);
        drop(spans);
        self.machine_cache()
            .requests
            .lock()
            .unwrap()
            .insert(id, key);
        self.machine_cache()
            .inflight
            .fetch_add(1, Ordering::Release);
        Ok(id)
    }

    /// The key of an in-flight Machine request, which it forgets.
    pub(crate) fn machine_request(&self, id: u64) -> Option<MachineBlockKey> {
        let machine = self.machine.get()?;
        let key = machine.requests.lock().unwrap().remove(&id);
        if key.is_some() {
            machine.inflight.fetch_sub(1, Ordering::Release);
        }
        key
    }

    /// Give up a Machine request whose compile will not be published.
    pub(crate) fn abandon_machine_tier_up(&self, key: MachineBlockKey, mem: &crate::Memory) {
        let source = {
            let mut spans = self.spans.write().unwrap();
            let source = spans
                .machine_spans()
                .take_request(&key)
                .and_then(|(_, source)| source);
            self.coverage_bytes
                .store(spans.coverage_bytes(), Ordering::Relaxed);
            source
        };
        if let Some(source) = source {
            self.release_source_tags(mem, &source);
        }
    }

    /// Publish a finished Machine compile: insert it into the Machine map
    /// (exception E3), or reject it exactly as an Application completion is
    /// rejected (`publish_tier_up`).
    pub(crate) fn publish_machine(
        &self,
        key: MachineBlockKey,
        block: CachedBlock,
        compile_failure: Option<crate::CompileFailureReason>,
        request_id: u64,
        on_mark: impl FnOnce(&[(u64, u32)]),
    ) -> bool {
        let mut spans = self.spans.write().unwrap();
        if spans
            .machine_spans()
            .pending
            .get(&key)
            .is_none_or(|p| p.tier.id != request_id)
        {
            #[cfg(feature = "test-hooks")]
            churn_rejected("superseded request");
            self.record_tier_bg_rejected();
            self.tier_bg_superseded.fetch_add(1, Ordering::Relaxed);
            self.code_lifetime().discard(&block);
            return false;
        }
        let (request, source_spans) = spans.machine_spans().take_request(&key).unwrap();
        self.coverage_bytes
            .store(spans.coverage_bytes(), Ordering::Relaxed);
        if request.tier.cancelled {
            #[cfg(feature = "test-hooks")]
            churn_rejected("cancelled by a store");
            self.record_tier_bg_rejected_generation();
            self.code_lifetime().discard(&block);
            return false;
        }
        let source_spans = source_spans.expect("a Machine request registers its sources");
        let mut map = self.machine_cache().map.write().unwrap();
        if map.get(&key).is_some_and(MachineUnit::is_suspect) {
            #[cfg(feature = "test-hooks")]
            let _scope = crate::churn::Scope::enter("replacement");
            self.retire_machine_unit(spans.machine_spans(), &mut map, &key);
        }
        if map.contains_key(&key) {
            #[cfg(feature = "test-hooks")]
            churn_rejected("already published");
            self.record_tier_bg_rejected();
            self.tier_bg_superseded.fetch_add(1, Ordering::Relaxed);
            self.code_lifetime().discard(&block);
            return false;
        }
        if matches!(block, CachedBlock::Interpreted(_)) {
            #[cfg(feature = "test-hooks")]
            churn_rejected("compile failed");
            self.record_tier_bg_compile_failed();
            if compile_failure.is_some_and(crate::CompileFailureReason::is_deterministic) {
                // A write to any source byte releases the suppression.
                on_mark(&source_spans);
                spans.machine_spans().cached.insert(key, source_spans);
                spans.machine_spans().interpreter_only.insert(key);
                self.coverage_bytes
                    .store(spans.coverage_bytes(), Ordering::Relaxed);
                self.tier_bg_interpreter_only
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.code_lifetime().discard(&block);
            return false;
        }
        on_mark(&source_spans);
        if !self.account_replace(None, 0, Some(&block), source_spans.len()) {
            #[cfg(feature = "test-hooks")]
            churn_rejected("over the cache budget");
            self.record_tier_bg_rejected();
            return false;
        }
        #[cfg(feature = "test-hooks")]
        if crate::churn::on() {
            crate::churn::note(crate::churn::Event::Published(key));
        }
        #[cfg(feature = "test-hooks")]
        if crate::churn::on() {
            crate::churn::diagnostic(
                if request.image.is_some() {
                    "publication/with-image"
                } else {
                    "publication/no-image"
                },
                crate::churn::scope(),
            );
            self.machine_cache()
                .retired_diagnostics
                .lock()
                .unwrap()
                .remove(&key);
        }
        let machine = spans.machine_spans();
        machine.charge(request.image.as_ref(), request.tier.live_ir.as_ref());
        map.insert(
            key,
            MachineUnit {
                block,
                live_ir: request.tier.live_ir,
                image: request.image,
                state: UnitState::Published,
            },
        );
        spans.machine_spans().interpreter_only.remove(&key);
        spans.machine_spans().cached.insert(key, source_spans);
        self.coverage_bytes
            .store(spans.coverage_bytes(), Ordering::Relaxed);
        self.record_tier_bg_published();
        self.machine_cache()
            .published
            .fetch_add(1, Ordering::Release);
        true
    }

    /// The Machine units and requests a write of `[lo, hi)` drops or
    /// cancels, under the spans lock; whether a unit was dropped.
    #[cold]
    #[inline(never)]
    fn drop_machine_victims(
        &self,
        spans: &mut SpanIndex,
        lo: u64,
        hi: u64,
        store: bool,
        batch: &mut crate::code_lifetime::MachineDropBatch<'_>,
    ) -> bool {
        let machine = spans.machine_spans();
        let mut victims = machine.cached.victims(lo, hi);
        if !store {
            victims.extend(machine.suspect.victims(lo, hi));
        }
        if !victims.is_empty() {
            let mut map = self.machine_cache().map.write().unwrap();
            self.invalidation_blocks_dropped
                .fetch_add(victims.len() as u64, Ordering::Relaxed);
            batch.revoke_units(
                victims
                    .iter()
                    .filter_map(|key| map.get(key))
                    .map(|unit| &unit.block),
            );
            let suspended: Vec<_> = if store {
                victims
                    .iter()
                    .map(|key| {
                        map.get(key)
                            .is_some_and(|unit| unit.image.is_some() && batch.suspend(unit.entry()))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let suspended_count = suspended.iter().filter(|s| **s).count();
            let mut skip = suspended_count.saturating_sub(MACHINE_SUSPECT_CAP);
            let all_cached = victims.len() == machine.cached.units.len();
            let move_sources = store
                && all_cached
                && machine.suspect.units.is_empty()
                && suspended_count == victims.len();
            let clear_sources = (!store
                && victims.len() == machine.cached.units.len() + machine.suspect.units.len())
                || (store
                    && all_cached
                    && machine.suspect.units.is_empty()
                    && suspended_count == 0);
            for (index, key) in victims.iter().enumerate() {
                #[cfg(feature = "test-hooks")]
                if crate::churn::on() {
                    if !store {
                        crate::churn::diagnostic("suspect-rejected", "store-flag-unset");
                        crate::churn::diagnostic("suspect/store-flag", crate::churn::scope());
                    } else if !map.get(key).is_some_and(|unit| unit.image.is_some()) {
                        crate::churn::diagnostic("suspect-rejected", "no-image");
                        crate::churn::diagnostic(
                            "suspect/no-image",
                            machine
                                .missing_images
                                .get(key)
                                .copied()
                                .unwrap_or("publication-unclassified"),
                        );
                    } else if !map.contains_key(key) {
                        crate::churn::diagnostic("suspect-rejected", "not-compiled");
                    }
                }
                if store && map.contains_key(key) {
                    self.machine_cache()
                        .rewrites
                        .get_or_init(Box::default)
                        .record(key.physical_pc);
                    #[cfg(feature = "test-hooks")]
                    crate::churn::diagnostic("history", "recorded");
                }
                if store && map.get(key).is_some_and(|unit| unit.image.is_some()) {
                    if suspended[index] {
                        if skip != 0 {
                            skip -= 1;
                            #[cfg(feature = "test-hooks")]
                            let _scope = crate::churn::Scope::enter("capacity");
                            self.retire_machine_unit_in_batch(machine, &mut map, key, batch, false);
                            #[cfg(feature = "test-hooks")]
                            crate::churn::diagnostic("suspect-pressure", "cap-evicted");
                            continue;
                        }
                        if machine.suspect.units.len() == MACHINE_SUSPECT_CAP {
                            let oldest = *machine.suspect_order.first_key_value().unwrap().1;
                            #[cfg(feature = "test-hooks")]
                            let _scope = crate::churn::Scope::enter("capacity");
                            self.retire_machine_unit_in_batch(
                                machine, &mut map, &oldest, batch, false,
                            );
                            #[cfg(feature = "test-hooks")]
                            crate::churn::diagnostic("suspect-pressure", "cap-evicted");
                        }
                        machine.suspend(*key, map.get_mut(key).unwrap(), move_sources);
                        #[cfg(feature = "test-hooks")]
                        if crate::churn::on() {
                            crate::churn::note(crate::churn::Event::UnitSuspected(*key));
                            crate::churn::note(crate::churn::Event::SuspectPressure(
                                machine.suspect_order.len() as u32,
                                MACHINE_SUSPECT_CAP as u32,
                            ));
                        }
                        continue;
                    }
                    #[cfg(feature = "test-hooks")]
                    crate::churn::diagnostic("suspect-rejected", "suspend-refused");
                }
                #[cfg(feature = "test-hooks")]
                if crate::churn::on()
                    && map.contains_key(key)
                    && !machine.suspect.units.contains_key(key)
                {
                    crate::churn::note(crate::churn::Event::UnitDropped(*key));
                }
                self.retire_machine_unit_in_batch(machine, &mut map, key, batch, clear_sources);
            }
            // Whole-index transfer avoids rebuilding identical physical coverage.
            if move_sources {
                std::mem::swap(&mut machine.cached, &mut machine.suspect);
            } else if clear_sources {
                machine.cached = SourceIndex::default();
                machine.suspect = SourceIndex::default();
                machine.suspect_order.clear();
                #[cfg(feature = "test-hooks")]
                crate::churn::note(crate::churn::Event::SuspectPressure(
                    0,
                    MACHINE_SUSPECT_CAP as u32,
                ));
            }
        }
        if lo < hi {
            for key in machine.pending_sources.victims(lo, hi) {
                #[cfg(feature = "test-hooks")]
                if crate::churn::on() {
                    crate::churn::note(crate::churn::Event::RequestCancelled);
                }
                machine.cancel_request(&key);
            }
        }
        !victims.is_empty()
    }

    pub(crate) fn tier_up_interpreter_only(&self, key: BlockKey) -> bool {
        let blocked = self.spans.read().unwrap().interpreter_only.contains(&key);
        if blocked {
            self.tier_bg_interpreter_only_skipped
                .fetch_add(1, Ordering::Relaxed);
        }
        blocked
    }

    /// Claim a background slot. Invalidation cancels its source snapshot but
    /// retains ownership until completion, preventing duplicate queued work.
    pub fn try_begin_tier_up(&self, key: BlockKey) -> bool {
        let mut spans = self.spans.write().unwrap();
        if spans.interpreter_only.contains(&key) {
            self.tier_bg_interpreter_only_skipped
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if spans.pending.contains_key(&key) {
            self.tier_bg_duplicates_skipped
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        spans.next_request = spans
            .next_request
            .checked_add(1)
            .expect("tier-up request IDs exhausted");
        let id = spans.next_request;
        spans.pending.insert(
            key,
            PendingTierUp {
                live_ir: None,
                queued_at: None,
                id,
                cancelled: false,
                generation: self.publication_generation(),
            },
        );
        spans.pending_bytes = spans
            .pending_bytes
            .max(table_bytes::<(BlockKey, PendingTierUp)>(
                spans.pending.capacity(),
            ));
        self.coverage_bytes
            .store(spans.coverage_bytes(), Ordering::Relaxed);
        true
    }

    /// Reconcile only retired request sources. Publication keeps its existing
    /// indexed insertion path; speculative lift tags have separate counted owners.
    pub(crate) fn release_source_tags(&self, mem: &crate::Memory, source: &[(u64, u32)]) {
        let spans = self.spans.read().unwrap();
        for &(start, len) in source {
            for page in span_pages(start, len) {
                if !spans.cached.pages.contains_key(&page)
                    && !spans.pending_sources.pages.contains_key(&page)
                    && !spans.machine.as_ref().is_some_and(|machine| {
                        machine.cached.pages.contains_key(&page)
                            || machine.pending_sources.pages.contains_key(&page)
                    })
                {
                    mem.release_code_registration(page);
                }
            }
        }
    }

    pub(crate) fn abandon_tier_up(&self, key: BlockKey, mem: &crate::Memory) {
        let source = {
            let mut spans = self.spans.write().unwrap();
            spans.pending.remove(&key);
            if spans.pending.is_empty() {
                spans.pending = HashMap::new();
                spans.pending_bytes = 0;
            }
            let source = spans.pending_sources.remove(&key);
            self.coverage_bytes
                .store(spans.coverage_bytes(), Ordering::Relaxed);
            source
        };
        if let Some(source) = source {
            self.release_source_tags(mem, &source);
        }
    }

    /// Release an unsubmitted request's slot, or explicitly abandon ownership.
    pub fn end_tier_up(&self, key: BlockKey) {
        let mut spans = self.spans.write().unwrap();
        spans.pending.remove(&key);
        if spans.pending.is_empty() {
            spans.pending = HashMap::new();
            spans.pending_bytes = 0;
        }
        spans.pending_sources.remove(&key);
        self.coverage_bytes
            .store(spans.coverage_bytes(), Ordering::Relaxed);
    }

    /// Requests still awaiting a completion, including canceled source snapshots.
    pub fn tier_pending_len(&self) -> usize {
        self.spans.read().unwrap().pending.len()
    }

    // Source reads precede registration, so this short window still uses the
    // global generation. Once registered, only overlapping writes cancel a request.
    pub(crate) fn prepare_tier_up(
        &self,
        key: BlockKey,
        source_spans: Vec<(u64, u32)>,
        generation: u64,
        on_mark: impl FnOnce(&[(u64, u32)]),
    ) -> Option<u64> {
        let mut spans = self.spans.write().unwrap();
        let pending = spans.pending.get_mut(&key)?;
        // Until sources are registered, any intervening write cancels the
        // request through its claim generation without mutating the pending map.
        if pending.cancelled
            || pending.generation != generation
            || self.publication_generation() != generation
        {
            return None;
        }
        on_mark(&source_spans);
        pending.queued_at =
            crate::time_stats::enabled().then(crate::time_stats::MonotonicTime::now);
        let id = pending.id;
        spans.pending_sources.insert(key, source_spans);
        self.coverage_bytes
            .store(spans.coverage_bytes(), Ordering::Relaxed);
        Some(id)
    }

    pub(crate) fn publish_tier_up(
        &self,
        key: BlockKey,
        block: CachedBlock,
        compile_failure: Option<crate::CompileFailureReason>,
        request_id: u64,
        on_mark: impl FnOnce(&[(u64, u32)]),
    ) -> bool {
        let mut spans = self.spans.write().unwrap();
        if spans.pending.get(&key).is_none_or(|p| p.id != request_id) {
            self.record_tier_bg_rejected();
            self.tier_bg_superseded.fetch_add(1, Ordering::Relaxed);
            self.code_lifetime().discard(&block);
            return false;
        }
        let pending = spans.pending.remove(&key).unwrap();
        if spans.pending.is_empty() {
            spans.pending = HashMap::new();
            spans.pending_bytes = 0;
        }
        let source_spans = spans.pending_sources.remove(&key);
        self.coverage_bytes
            .store(spans.coverage_bytes(), Ordering::Relaxed);
        if pending.cancelled
            || (source_spans.is_none() && pending.generation != self.publication_generation())
        {
            self.record_tier_bg_rejected_generation();
            self.code_lifetime().discard(&block);
            return false;
        }
        let mut map = self.map.write();
        if !matches!(map.get(&key), Some(CachedBlock::Interpreted(_))) {
            self.record_tier_bg_rejected();
            self.tier_bg_superseded.fetch_add(1, Ordering::Relaxed);
            self.code_lifetime().discard(&block);
            return false;
        }
        let source_spans = source_spans.expect("submitted tier-up has source spans");
        if matches!(block, CachedBlock::Interpreted(_)) {
            self.record_tier_bg_compile_failed();
            let reason = compile_failure.unwrap_or(crate::CompileFailureReason::OtherBackendError);
            let counter = match reason {
                crate::CompileFailureReason::DescriptorLimit => {
                    &self.tier_bg_failed_descriptor_limit
                }
                crate::CompileFailureReason::CodeSpace => &self.tier_bg_failed_code_space,
                crate::CompileFailureReason::OtherBackendError
                | crate::CompileFailureReason::Unclassified => &self.tier_bg_failed_other_backend,
            };
            counter.fetch_add(1, Ordering::Relaxed);
            if compile_failure.is_some_and(crate::CompileFailureReason::is_deterministic) {
                // Index all failed region sources, including uncached successors:
                // a write to any of them must release the suppression marker.
                on_mark(&source_spans);
                spans.insert(key, source_spans);
                self.coverage_bytes
                    .store(spans.coverage_bytes(), Ordering::Relaxed);
                spans.interpreter_only.insert(key);
                spans.suppression_bytes = spans
                    .suppression_bytes
                    .max(table_bytes::<BlockKey>(spans.interpreter_only.capacity()));
                self.coverage_bytes
                    .store(spans.coverage_bytes(), Ordering::Relaxed);
                self.tier_bg_interpreter_only
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.code_lifetime().discard(&block);
            return false;
        }
        on_mark(&source_spans);
        if !self.account_replace(
            map.get(&key),
            spans
                .cached
                .units
                .get(&key)
                .map_or(0, |sources| sources.len()),
            Some(&block),
            source_spans.len(),
        ) {
            self.record_tier_bg_rejected();
            return false;
        }
        map.insert(key, block);
        spans.insert(key, source_spans);
        self.coverage_bytes
            .store(spans.coverage_bytes(), Ordering::Relaxed);
        self.hotness.write().unwrap().remove(&key);
        self.record_tier_bg_published();
        if let Some(start) = pending.queued_at {
            let ns = start.elapsed_ns();
            self.tier_up_latency_ns
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |old| {
                    Some(old.saturating_add(ns))
                })
                .ok();
            self.tier_up_latency_count
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |old| {
                    Some(old.saturating_add(1))
                })
                .ok();
        }
        true
    }

    pub(crate) fn record_tier_bg_submitted(&self) {
        self.tier_bg_submitted.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_tier_bg_completed(&self) {
        self.tier_bg_completed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_tier_bg_rejected_generation(&self) {
        self.record_tier_bg_rejected();
        self.tier_bg_rejected_generation
            .fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_tier_bg_compile_failed(&self) {
        self.record_tier_bg_rejected();
        self.tier_bg_rejected_compile_failed
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record a background tier-up completion published into the cache.
    pub fn record_tier_bg_published(&self) {
        self.tier_bg_published.fetch_add(1, Ordering::Relaxed);
    }

    /// Background tier-up completions published (interp → compiled swap landed).
    pub fn tier_bg_published(&self) -> u64 {
        self.tier_bg_published.load(Ordering::Relaxed)
    }

    /// Record a background completion discarded at publication.
    pub fn record_tier_bg_rejected(&self) {
        self.tier_bg_rejected.fetch_add(1, Ordering::Relaxed);
    }

    /// Background tier-up completions dropped at publish time.
    pub fn tier_bg_rejected(&self) -> u64 {
        self.tier_bg_rejected.load(Ordering::Relaxed)
    }

    /// Cache a materialized unit keyed by `pc`, covering the given guest byte
    /// `spans` (one for a single block, several for a superblock). `on_mark` tags
    /// the covered code pages (§10) and runs **under the spans lock**, so it is
    /// serialized against `invalidate_overlapping`'s page-tag clear — a concurrent
    /// SMC drop can't wipe the tag of a block being inserted here.
    pub fn insert(
        &self,
        key: BlockKey,
        block: CachedBlock,
        spans: Vec<(u64, u32)>,
        on_mark: impl FnOnce(&[(u64, u32)]),
    ) {
        self.insert_checked(key, block, spans, |sp| {
            on_mark(sp);
            true
        });
    }

    /// Private interpreted proofs use the proof generation
    /// ([`Self::proof_generation`]) rather than shared dispatch keys.
    /// Serialize physical source tagging with SMC drains; any later
    /// invalidation rejects the entire private proof generation.
    pub(crate) fn register_private_sources(
        &self,
        generation: SourceGeneration,
        on_mark: impl FnOnce(),
    ) -> bool {
        let _spans = self.spans.write().unwrap();
        if self.proof_generation() != generation {
            return false;
        }
        // Drained writes from here on record their bytes (`written_since`).
        // A drain that has not seen this yet leaves a gap: every proof drops.
        self.private_sources.store(true, Ordering::Relaxed);
        on_mark();
        true
    }

    /// A drained code write `[lo, hi)` lying inside a live instruction field
    /// (xj-to9.46), from `Vm::handle_smc`'s recording drain or from its store site
    /// (`live::absorb_at_store`, xj-to9.48). Every private
    /// proof over those bytes reads them when it executes (`vm/legacy/live.rs`),
    /// so if no shared unit or pending shared source covers them either, the
    /// write advances only the shared publication generation, cancelling
    /// in-flight shared lifts, and not the proof generation: no proof map
    /// drops a proof and no link ends. Returns whether it was absorbed;
    /// otherwise the caller invalidates as for any code write.
    pub(crate) fn absorb_written(&self, lo: u64, hi: u64) -> bool {
        let spans = self.spans.read().unwrap();
        if Self::absorption_blocked(&spans, lo, hi) {
            return false;
        }
        if spans
            .machine
            .as_ref()
            .is_some_and(|m| m.suspect.coverage_overlap(lo, hi).0)
        {
            drop(spans);
            return self.absorb_suspect_written(lo, hi);
        }
        self.finish_absorption(lo, hi)
    }

    fn absorption_blocked(spans: &SpanIndex, lo: u64, hi: u64) -> bool {
        spans.cached.coverage_overlap(lo, hi).0
            || (spans.pending_sources.coverage.root.is_some()
                && spans.pending_sources.coverage_overlap(lo, hi).0)
            || spans
                .machine
                .as_ref()
                .is_some_and(|m| m.coverage_overlap(lo, hi).0)
    }

    #[cold]
    #[inline(never)]
    fn absorb_suspect_written(&self, lo: u64, hi: u64) -> bool {
        let mut spans = self.spans.write().unwrap();
        // A live publication or request may have appeared while upgrading.
        if Self::absorption_blocked(&spans, lo, hi) {
            return false;
        }
        let lifetime = self.code_lifetime();
        let mut batch = lifetime.machine_drop_batch();
        if let Some(machine) = spans.machine.as_deref_mut() {
            let victims = machine.suspect.victims(lo, hi);
            if !victims.is_empty() {
                let mut map = self.machine_cache().map.write().unwrap();
                #[cfg(feature = "test-hooks")]
                let _scope = crate::churn::Scope::enter("absorption");
                for key in victims {
                    self.retire_machine_unit_in_batch(machine, &mut map, &key, &mut batch, false);
                }
            }
        }
        self.coverage_bytes
            .store(spans.coverage_bytes(), Ordering::Relaxed);
        if self.invalidate_pending_fetches {
            batch.on(Event::LivePatch);
        }
        drop(batch);
        self.on::<false>(Event::LivePatch, lo, hi);
        true
    }

    fn finish_absorption(&self, lo: u64, hi: u64) -> bool {
        self.on::<false>(Event::LivePatch, lo, hi);
        if self.invalidate_pending_fetches {
            self.code_lifetime().on(Event::LivePatch);
        }
        true
    }

    /// A live-field promotion (xj-to9.46, `vm/legacy/live.rs`): a recorded
    /// advance of the proof generation over the promoted instruction's bus
    /// bytes `[lo, hi)`, so every private proof over them drops and a lift
    /// that read the generation before it fails registration. It is not a
    /// drained store; like one, its range is exactly the bytes whose proofs
    /// may no longer hold (they may bake the field), so it may record.
    pub(crate) fn advance_for_promotion(&self, lo: u64, hi: u64) {
        let _spans = self.spans.read().unwrap();
        #[cfg(feature = "test-hooks")]
        let _tag = advance_kind::Tag::new(advance_kind::PROMOTION);
        self.on::<true>(Event::Promotion, lo, hi);
    }

    pub(crate) fn insert_checked(
        &self,
        key: BlockKey,
        block: CachedBlock,
        spans: Vec<(u64, u32)>,
        on_mark: impl FnOnce(&[(u64, u32)]) -> bool,
    ) -> bool {
        let sp = self.spans.write().unwrap();
        self.insert_locked(sp, key, block, spans, on_mark)
    }

    /// Attach the cold image owner in the existing source publication window.
    /// Capture itself takes no global lock. Common insertions keep their narrow
    /// source records and the ordinary insertion's calling convention.
    #[cold]
    pub(crate) fn insert_checked_image(
        &self,
        key: BlockKey,
        ir: &Arc<IrBlock>,
        sources: Vec<(u64, u32)>,
        image: Arc<MachineLiftImage>,
        on_mark: impl FnOnce(&[(u64, u32)]) -> bool,
    ) -> bool {
        let mut sp = self.spans.write().unwrap();
        let mut mp = self.map.write();
        let block = CachedBlock::Interpreted(ir.clone());
        if !on_mark(&sources) {
            return false;
        }
        if !self.account_replace(
            mp.get(&key),
            sp.cached.units.get(&key).map_or(0, Vec::len),
            Some(&block),
            sources.len(),
        ) {
            return false;
        }
        mp.insert(key, block);
        sp.insert(key, sources);
        let machine = sp.machine_spans();
        machine.shared_image_bytes += image.weight() as u64;
        machine.shared_images.insert(
            key,
            SharedMachineProof {
                ir: ir.clone(),
                image,
            },
        );
        self.coverage_bytes
            .store(sp.coverage_bytes(), Ordering::Relaxed);
        true
    }

    /// [`Self::insert_checked`] of a unit with the one span `span`, whose
    /// list reuses one a code write dropped (xj-to9.71).
    pub(crate) fn insert_checked_span(
        &self,
        key: BlockKey,
        block: CachedBlock,
        span: (u64, u32),
        on_mark: impl FnOnce(&[(u64, u32)]) -> bool,
    ) -> bool {
        let mut sp = self.spans.write().unwrap();
        // Exactly one entry, as `vec![span]` allocates: the index accounts capacity.
        let mut spans = sp
            .spare_spans
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(1));
        spans.push(span);
        self.insert_locked(sp, key, block, spans, on_mark)
    }

    fn insert_locked(
        &self,
        mut sp: std::sync::RwLockWriteGuard<'_, SpanIndex>,
        key: BlockKey,
        block: CachedBlock,
        spans: Vec<(u64, u32)>,
        on_mark: impl FnOnce(&[(u64, u32)]) -> bool,
    ) -> bool {
        let mut mp = self.map.write();
        if !on_mark(&spans) {
            self.code_lifetime().discard(&block);
            return false;
        }
        if !self.account_replace(
            mp.get(&key),
            sp.cached.units.get(&key).map_or(0, |sources| sources.len()),
            Some(&block),
            spans.len(),
        ) {
            return false;
        }
        mp.insert(key, block);
        sp.insert(key, spans);
        self.coverage_bytes
            .store(sp.coverage_bytes(), Ordering::Relaxed);
        true
    }

    /// SMC invalidation (§10): drop every cached unit *any* of whose guest spans
    /// overlaps `[lo, hi)` and report their entry addresses. Only units indexed on
    /// the touched pages are checked, across every decode/FP mode.
    ///
    /// `on_clear_page` runs under the spans lock, only when no unit remains on
    /// any page touched by `[lo, hi)`. Thus byte-precise writes preserve live page
    /// tags, and a concurrent insert cannot have its mark wiped by a late clear.
    pub fn invalidate_overlapping(
        &self,
        lo: u64,
        hi: u64,
        on_clear_page: impl FnOnce(),
    ) -> Vec<BlockKey> {
        self.invalidate_for(Event::HostWrite, lo, hi, on_clear_page)
    }

    /// [`Self::invalidate_overlapping`] for `event`: a host write, a map or
    /// an unmap (`vm::invalidation`).
    pub(crate) fn invalidate_for(
        &self,
        event: Event,
        lo: u64,
        hi: u64,
        on_clear_page: impl FnOnce(),
    ) -> Vec<BlockKey> {
        let mut victims = Vec::new();
        self.invalidate_range::<false, false, false>(
            event,
            lo,
            hi,
            |empty| {
                if empty {
                    on_clear_page();
                }
            },
            Some(&mut victims),
        );
        victims
    }

    pub(crate) fn invalidate_child_written(
        &self,
        lo: u64,
        hi: u64,
        on_clear_page: impl FnOnce(),
    ) -> Vec<BlockKey> {
        #[cfg(feature = "test-hooks")]
        let _tag = advance_kind::Tag::new(advance_kind::CHILD);
        let mut victims = Vec::new();
        self.invalidate_range::<true, false, false>(
            Event::CodeStore,
            lo,
            hi,
            |empty| {
                if empty {
                    on_clear_page();
                }
            },
            Some(&mut victims),
        );
        victims
    }

    // Drained writes serialize with source publication, including victim-free writes.
    // Returns whether a cached unit dropped.
    pub(crate) fn invalidate_written(&self, lo: u64, hi: u64, on_write: impl FnOnce(bool)) -> bool {
        #[cfg(feature = "test-hooks")]
        let _tag = advance_kind::Tag::new(advance_kind::UNRECORDED_DRAIN);
        self.invalidate_range::<false, false, true>(Event::CodeStore, lo, hi, on_write, None)
    }

    /// [`Self::invalidate_written`], recording the written bytes for private
    /// proof maps (`written_since`, xj-to9.45).
    #[cold]
    #[inline(never)]
    pub(crate) fn invalidate_written_recorded(
        &self,
        lo: u64,
        hi: u64,
        on_write: impl FnOnce(bool),
    ) -> bool {
        self.invalidate_range::<false, true, true>(Event::CodeStore, lo, hi, on_write, None)
    }

    // Returns whether a cached unit dropped; `keep` receives the dropped keys.
    fn invalidate_range<const CHILD: bool, const RECORD: bool, const STORE: bool>(
        &self,
        event: Event,
        lo: u64,
        hi: u64,
        on_write: impl FnOnce(bool),
        keep: Option<&mut Vec<BlockKey>>,
    ) -> bool {
        #[cfg(feature = "test-hooks")]
        let _scope = crate::churn::Scope::enter(if STORE {
            "coverage"
        } else if CHILD {
            "child"
        } else if crate::churn::on() && crate::churn::scope() == "map" {
            "map"
        } else if lo == 0 && hi == u64::MAX {
            "clear"
        } else {
            "coverage"
        });
        if !STORE {
            if let Some(history) = self
                .machine
                .get()
                .and_then(|machine| machine.rewrites.get())
            {
                history.forget(lo, hi);
            }
        }
        self.invalidation_calls.fetch_add(1, Ordering::Relaxed);
        {
            let spans = self.spans.read().unwrap();
            let (overlap, on_page) = spans.cached.coverage_overlap(lo, hi);
            // Empty pending coverage has no source spans. The cached query
            // already sends conservative wide ranges to the slow path.
            // Compiled Machine units and their requests (decision-30 §2)
            // answer with the pending sources, out of line: until a Machine
            // request is made, this costs one more test.
            let suspect_overlap = !STORE
                && spans
                    .machine
                    .as_ref()
                    .is_some_and(|m| m.suspect.coverage_overlap(lo, hi).0);
            let (pending_overlap, pending_on_page) =
                if spans.pending_sources.coverage.root.is_none() && spans.machine.is_none() {
                    (false, false)
                } else {
                    spans.secondary_overlap(lo, hi)
                };
            if !overlap && !pending_overlap && !suspect_overlap {
                // §10: publication requires the exclusive spans lock. If it won
                // first, this reader sees its coverage bits. Otherwise this write
                // advances the generation before releasing the read lock, so the
                // publisher rejects source bytes read before the store. Concurrent
                // victim-free writers may share this lock; fetch_add preserves all
                // generation advances. Temporary lift tags precede source reads and
                // survive this clear even though they have no coverage bits yet.
                // Registration/publication drains queued tagged-store notifications
                // before checking the pre-read generation under the exclusive lock;
                // a miss drained by another vCPU still bumps that generation here.
                // Thus an unregistered lift cannot publish its pre-store snapshot.
                // After registration, coverage overlap cancels the request instead.
                // Page-tag clears also remain under the lock.
                on_write(!on_page && !pending_on_page);
                self.on::<RECORD>(event, lo, hi);
                if CHILD || self.invalidate_pending_fetches {
                    self.code_lifetime().on(event);
                }
                return false;
            }
        }
        // Recompute after upgrading the lock: publication may have intervened.
        let mut spans = self.spans.write().unwrap();
        let mut victims = std::mem::take(&mut spans.victims);
        spans.cached.victims_into(lo, hi, &mut victims);
        let mut map = (!victims.is_empty()).then(|| self.map.write());
        let lifetime = self.code_lifetime();
        let mut batch = lifetime.machine_drop_batch();
        let machine_victims = spans.machine.is_some()
            && self.drop_machine_victims(&mut spans, lo, hi, STORE, &mut batch);
        if let Some(map) = map.as_mut() {
            self.invalidation_blocks_dropped
                .fetch_add(victims.len() as u64, Ordering::Relaxed);
            let mut hotness = self.hotness.write().unwrap();
            batch.remove_publications(victims.iter().filter_map(|key| map.get(key)));
            for entry in &victims {
                self.account_memory_replace(
                    map.get(entry),
                    spans
                        .cached
                        .units
                        .get(entry)
                        .map_or(0, |sources| sources.len()),
                    None,
                    0,
                );
                spans.interpreter_only.remove(entry);
                if spans.interpreter_only.is_empty() {
                    // Reclaim allocated suppression storage; an untouched empty
                    // table has no allocation to release or hash seed to replace.
                    if spans.interpreter_only.capacity() != 0 {
                        spans.interpreter_only = HashSet::new();
                    }
                    spans.suppression_bytes = 0;
                }
                if spans.machine.is_some() {
                    spans.remove_image(entry);
                }
                if let Some(mut list) = spans.cached.remove(entry) {
                    if list.capacity() == 1 && spans.spare_spans.len() < SPARE_SPANS {
                        list.clear();
                        spans.spare_spans.push(list);
                    }
                }
                if let Some(block) = map.remove(entry) {
                    self.recycle(*entry, block);
                }
                hotness.remove(entry);
            }
            self.coverage_bytes
                .store(spans.coverage_bytes(), Ordering::Relaxed);
        }
        if lo < hi {
            for key in spans.pending_sources.victims(lo, hi) {
                spans.pending.get_mut(&key).unwrap().cancelled = true;
                spans.pending_sources.remove(&key);
            }
        }
        self.coverage_bytes
            .store(spans.coverage_bytes(), Ordering::Relaxed);
        if CHILD || self.invalidate_pending_fetches {
            batch.on(event);
        } else if !victims.is_empty() || machine_victims {
            // The victims' slots are clear; a block without a unit has none.
            batch.advance();
        }
        drop(batch);
        on_write(
            !spans.pending_sources.has_units(lo, hi)
                && !spans.cached.has_units(lo, hi)
                && !spans
                    .machine
                    .as_ref()
                    .is_some_and(|machine| machine.has_units(lo, hi)),
        );
        // A source span may have been read but not cached yet. Reject its
        // publication even when all currently cached spans survive this write.
        self.on::<RECORD>(event, lo, hi);
        let dropped = !victims.is_empty();
        if let Some(keep) = keep {
            keep.extend_from_slice(&victims);
        }
        victims.clear();
        if victims.capacity() <= VICTIMS_RETAINED {
            spans.victims = victims;
        }
        dropped
    }
}

/// Test-only: a Machine publication rejected for `why` (the churn census).
#[cfg(feature = "test-hooks")]
#[cold]
fn churn_rejected(why: &'static str) {
    if crate::churn::on() {
        crate::churn::note(crate::churn::Event::Rejected(why));
    }
}

impl Drop for TranslationCache {
    fn drop(&mut self) {
        self.code_lifetime()
            .remove_publications(self.map.exclusive_values());
        self.code_lifetime().remove_publications(
            self.machine
                .get_mut()
                .map(|machine| machine.map.get_mut().unwrap())
                .into_iter()
                .flat_map(|map| map.values())
                .map(|unit| &unit.block),
        );
    }
}

impl Default for TranslationCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compiled() -> CachedBlock {
        CachedBlock::Compiled {
            entry: CompiledPtr::new(std::ptr::null()),
        }
    }

    /// A Long64 key at `addr` — the shape most cache tests key by.
    fn k(addr: u64) -> BlockKey {
        BlockKey::new(addr, CpuMode::Long64)
    }

    #[test]
    fn dispatch_hash_spreads_aligned_addresses_and_keys_all_modes() {
        use std::hash::{BuildHasher, BuildHasherDefault};
        let hasher = BuildHasherDefault::<cache_hash::BlockHasher>::default();
        for stride in [1, 16, 32, 4096, 65536] {
            let mut buckets = [0; 4096];
            let mut hashes = HashSet::new();
            for i in 0..4096 {
                let hash = hasher.hash_one(k(0x10000 + i * stride));
                assert!(hashes.insert(hash));
                buckets[hash as usize & 4095] += 1;
            }
            assert!(buckets.iter().filter(|&&n| n != 0).count() > 2300);
            assert!(buckets.into_iter().max().unwrap() < 12);
        }
        let mut hashes = HashSet::new();
        for mode in [CpuMode::Long64, CpuMode::Compat32, CpuMode::Real16] {
            for mxcsr in [0, 0x2000, 0x4000, 0x6000, 0x8000, 0x40, 0xe040] {
                assert!(hashes.insert(hasher.hash_one(BlockKey::with_mxcsr(0, mode, mxcsr))));
            }
        }
    }

    #[test]
    fn overlap_counts_are_exact_past_narrow_overflow_and_release_early() {
        let mut coverage = CoverageIndex::default();
        coverage.cover(0, 63, 66);
        let single = coverage.bytes;
        for _ in 1..600 {
            coverage.cover(0, 63, 66);
        }
        let extra = coverage.page_mut(0).extra.as_ref().unwrap();
        assert_eq!(extra.overflow.len(), 3);
        assert_eq!(
            coverage.bytes,
            single
                + std::mem::size_of::<ExtraCoverage>() as u64
                + 4 * std::mem::size_of::<(u16, usize)>() as u64
        );
        for owners in (1..600).rev() {
            coverage.uncover(0, 63, 66);
            assert_eq!(coverage.page(0).unwrap()[0], 1 << 63);
            assert_eq!(coverage.page(0).unwrap()[1], 3);
            if owners == 16 {
                let extra = coverage.page_mut(0).extra.as_ref().unwrap();
                assert_eq!(extra.overflow.capacity(), 0);
                assert_eq!(
                    coverage.bytes,
                    single + std::mem::size_of::<ExtraCoverage>() as u64
                );
            }
            if owners == 1 {
                assert_eq!(coverage.bytes, single);
                assert!(coverage.page_mut(0).extra.is_none());
            }
        }
        coverage.uncover(0, 63, 66);
        assert!(coverage.page(0).unwrap().iter().all(|&bits| bits == 0));
        coverage.remove_page(0);
        assert_eq!(coverage.bytes, 0);
    }

    #[test]
    fn index_memory_counts_unregistered_and_cancelled_pending_slots() {
        let c = TranslationCache::new();
        assert!(c.try_begin_tier_up(k(0x1000)));
        let claim = c.memory_stats().coverage_index_bytes;
        assert!(claim > 0);
        assert!(c
            .prepare_tier_up(
                k(0x1000),
                vec![(0x1000, 4)],
                c.publication_generation(),
                |_| {}
            )
            .is_some());
        assert!(c.memory_stats().coverage_index_bytes > claim);
        c.invalidate_overlapping(0x1000, 0x1001, || {});
        assert_eq!(c.memory_stats().coverage_index_bytes, claim);
        c.end_tier_up(k(0x1000));
        assert_eq!(c.memory_stats().coverage_index_bytes, 0);
    }

    #[test]
    fn compact_membership_checks_gaps_and_repeated_spans() {
        let mut index = <SourceIndex>::default();
        index.insert(k(0), vec![(10, 4), (100, 4), (10, 4)]);
        assert!(index.victims(50, 51).is_empty());
        assert_eq!(index.victims(103, 104), vec![k(0)]);
        index.remove(&k(0));
        assert_eq!(index.bytes(), 0);
        assert_eq!(std::mem::size_of::<(BlockKey, PageSpans)>(), 24);
    }

    #[test]
    fn index_memory_reclaims_full_membership_tables_after_removal() {
        let mut index = <SourceIndex>::default();
        for i in 0..1792 {
            index.insert(k(i), vec![(0, 1)]);
        }
        for i in 0..1792 {
            index.remove(&k(i));
        }
        assert_eq!(index.bytes(), 0);
    }

    #[test]
    fn index_memory_counts_retained_pending_capacity_after_deletion() {
        let c = TranslationCache::new();
        for i in 0..1792 {
            assert!(c.try_begin_tier_up(k(i)));
        }
        let allocated = c.memory_stats().coverage_index_bytes;
        for i in 0..1791 {
            c.end_tier_up(k(i));
            assert_eq!(c.memory_stats().coverage_index_bytes, allocated);
        }
        c.end_tier_up(k(1791));
        assert_eq!(c.memory_stats().coverage_index_bytes, 0);
    }

    #[test]
    fn realistic_cache_index_memory_report() {
        let c = TranslationCache::new();
        for i in 0..31_000u64 {
            let page = (i / 32 + 1) * 4096;
            let slot = i % 32;
            let spans = if slot < 16 {
                vec![(page + slot * 128, 64)]
            } else {
                (0..4)
                    .map(|j| {
                        (
                            page + ((slot - 16 + j) % 16) * 128 + u64::from(j == 0) * 4,
                            if j == 0 { 60 } else { 64 },
                        )
                    })
                    .collect()
            };
            c.insert(
                k(page + (slot % 16) * 128 + u64::from(slot >= 16) * 4),
                compiled(),
                spans,
                |_| {},
            );
        }
        let bytes = c.memory_stats().coverage_index_bytes;
        println!("cache_index,keys=31000,keys_per_page=32,bytes={bytes}");
        // Same workload measured on main 73ed5d6, including membership tables
        // and source-vector capacity with the same table allocation estimate.
        const MAIN_INDEX_BYTES: u64 = 5_112_784;
        assert!(bytes <= 2 * MAIN_INDEX_BYTES, "index bytes: {bytes}");
        let spans = c.spans.read().unwrap();
        let index = &spans.cached;
        let allocations = index
            .units
            .values()
            .map(|spans| spans.capacity() * std::mem::size_of::<(u64, u32)>())
            .sum::<usize>() as u64
            + index
                .pages
                .values()
                .map(|membership| membership.bytes)
                .sum::<u64>();
        assert_eq!(index.allocation_bytes, allocations);
    }

    #[test]
    fn disjoint_writes_share_the_span_read_lock_with_registered_sources() {
        use std::sync::mpsc;
        use std::time::Duration;
        for pending in [false, true] {
            let c = Arc::new(TranslationCache::new());
            if pending {
                pending_region(&c);
            } else {
                c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
            }
            let generation = c.publication_generation();
            let reader = c.spans.read().unwrap();
            let (tx, rx) = mpsc::channel();
            let writer = {
                let c = c.clone();
                std::thread::spawn(move || {
                    let result = c.invalidate_written(0x3800, 0x3801, |empty| {
                        assert_eq!(empty, !pending);
                    });
                    tx.send(result).unwrap();
                })
            };
            let result = rx.recv_timeout(Duration::from_secs(5));
            drop(reader);
            writer.join().unwrap();
            assert!(!result.expect("disjoint write must finish with a shared reader"));
            assert_eq!(c.publication_generation(), generation + 1);
        }
    }

    #[test]
    fn removing_sources_never_rebuilds_unrelated_page_survivors() {
        for pending in [false, true] {
            let c = TranslationCache::new();
            for i in 0..1000 {
                let key = k(0x4000 + i);
                if pending {
                    assert!(c.try_begin_tier_up(key));
                    assert!(c
                        .prepare_tier_up(
                            key,
                            vec![(0x3000 + i, 1)],
                            c.publication_generation(),
                            |_| {}
                        )
                        .is_some());
                } else {
                    c.insert(key, compiled(), vec![(0x3000 + i, 1)], |_| {});
                }
            }
            let victim = k(0x1000);
            // Repeated and overlapping spans within one unit count separately.
            let source = vec![(0x1000, 4), (0x3000, 66), (0x3040, 4), (0x3000, 66)];
            if pending {
                assert!(c.try_begin_tier_up(victim));
                assert!(c
                    .prepare_tier_up(victim, source, c.publication_generation(), |_| {})
                    .is_some());
            } else {
                c.insert(victim, compiled(), source, |_| {});
            }
            let victims = c.invalidate_overlapping(0x1000, 0x1001, || {});
            assert_eq!(victims, if pending { vec![] } else { vec![victim] });
            let spans = c.spans.read().unwrap();
            let index = if pending {
                &spans.pending_sources
            } else {
                &spans.cached
            };
            assert_eq!(index.coverage.uncovered_ranges, 4);
            assert_eq!(index.units.len(), 1000);
            assert_eq!(index.victims(0x3041, 0x3042), vec![k(0x4041)]);
            assert!(!index.coverage_overlap(0x33e8, 0x33e9).0);
        }
    }

    #[test]
    fn many_page_victims_are_emitted_once_per_unit() {
        let mut index = <SourceIndex>::default();
        let spans: Vec<_> = (1..=2048).rev().map(|page| (page * 4096 + 63, 2)).collect();
        index.insert(k(0x1000), spans.clone());
        index.insert(k(0x2000), spans);
        let mut victims = index.victims(0, u64::MAX);
        victims.sort_by_key(|key| key.guest_addr);
        assert_eq!(victims, vec![k(0x1000), k(0x2000)]);
        assert_eq!(index.victims(0x1040, 0x1041).len(), 2);
        assert!(index.victims(0x1041, 0x2000).is_empty());
        index.remove(&k(0x1000));
        assert_eq!(index.victims(0, u64::MAX), vec![k(0x2000)]);
        index.remove(&k(0x2000));
        assert_eq!(index.coverage.bytes, 0);
    }

    #[test]
    fn byte_coverage_preserves_shared_tails_and_reclaims_sparse_storage() {
        let c = TranslationCache::new();
        let entries = [
            (k(0x1000), vec![(0x103f, 66), (0x1ffe, 4)]),
            (k(0x1100), vec![(0x1040, 2), (0x2000, 4)]),
            (k(u64::MAX - 8), vec![(u64::MAX - 8, 4)]),
        ];
        for (key, spans) in &entries {
            c.insert(*key, compiled(), spans.clone(), |_| {});
        }
        assert!(c.memory_stats().coverage_index_bytes >= 3 * 512);
        for addr in 0x1000..0x3000 {
            for bytes in [1, 2, 8, 65] {
                let end = addr + bytes;
                let expected = entries
                    .iter()
                    .flat_map(|(_, spans)| spans)
                    .any(|&(start, len)| start < end && addr < start + u64::from(len));
                assert_eq!(
                    c.spans.read().unwrap().cached.coverage_overlap(addr, end).0,
                    expected,
                    "coverage at {addr:#x}..{end:#x}"
                );
            }
        }
        assert_eq!(
            c.invalidate_overlapping(0x103f, 0x1040, || {}),
            vec![entries[0].0]
        );
        // The removed block shared these bytes with a different unit.
        assert_eq!(
            c.invalidate_overlapping(0x1041, 0x1042, || {}),
            vec![entries[1].0]
        );
        assert!(c.invalidate_overlapping(0x2000, 0x2001, || {}).is_empty());
        assert_eq!(
            c.invalidate_overlapping(u64::MAX - 5, u64::MAX - 4, || {}),
            vec![entries[2].0]
        );
        assert_eq!(c.memory_stats().coverage_index_bytes, 0);
        c.insert(k(0), compiled(), vec![(0, 1)], |_| {});
        assert_eq!(
            c.memory_stats().coverage_index_bytes,
            std::mem::size_of::<PageCoverage>() as u64
                + table_bytes::<(BlockKey, Vec<(u64, u32)>)>(3)
                + table_bytes::<(u64, PageMembership<BlockKey, std::hash::RandomState>)>(3)
                + table_bytes::<(BlockKey, PageSpans)>(3)
                + std::mem::size_of::<(u64, u32)>() as u64
        );
        assert_eq!(c.invalidate_overlapping(0, 1, || {}), vec![k(0)]);
        assert_eq!(c.memory_stats().coverage_index_bytes, 0);
    }

    #[test]
    fn concurrent_rejected_writes_both_advance_publication_generation() {
        let c = TranslationCache::new();
        c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
        let generation = c.publication_generation();
        let rendezvous = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            for lo in [0x1800, 0x1801] {
                let rendezvous = &rendezvous;
                let c = &c;
                scope.spawn(move || {
                    assert!(!c.invalidate_written(lo, lo + 1, |empty| {
                        assert!(!empty);
                        rendezvous.wait();
                    }));
                });
            }
        });
        assert_eq!(c.publication_generation(), generation + 2);
        assert!(!c.upgrade(k(0x1000), compiled(), (0x1000, 4), generation));
    }

    #[test]
    fn disjoint_write_cancels_unregistered_request_without_exclusive_lock() {
        let c = TranslationCache::new();
        assert!(c.try_begin_tier_up(k(0x1000)));
        let reader = c.spans.read().unwrap();
        assert!(c.invalidate_overlapping(0x1800, 0x1801, || {}).is_empty());
        drop(reader);
        // Re-reading the generation must not revive a claim canceled during its
        // source-read window. Ownership still lasts until end_tier_up.
        assert!(c
            .prepare_tier_up(
                k(0x1000),
                vec![(0x1000, 4)],
                c.publication_generation(),
                |_| {}
            )
            .is_none());
        assert!(!c.try_begin_tier_up(k(0x1000)));
        c.end_tier_up(k(0x1000));
    }

    #[test]
    fn pending_coverage_is_reclaimed_on_end_and_cancellation() {
        let c = TranslationCache::new();
        pending_region(&c);
        let with_pending = c.memory_stats().coverage_index_bytes;
        c.end_tier_up(k(0x1000));
        assert!(c.memory_stats().coverage_index_bytes < with_pending);
        let cached_only = c.memory_stats().coverage_index_bytes;
        let id = pending_region(&c);
        c.invalidate_overlapping(0x3001, 0x3002, || {});
        assert!(c.memory_stats().coverage_index_bytes > cached_only);
        assert!(!c.publish_tier_up(k(0x1000), compiled(), None, id, |_| {}));
        c.invalidate_overlapping(0x1000, 0x1004, || {});
        assert_eq!(c.memory_stats().coverage_index_bytes, 0);
    }

    #[test]
    fn abandoning_request_releases_index_and_tags_but_preserves_lift_owner() {
        let mem = crate::Memory::new(crate::MemoryModel::Flat { size: 0x6000 });
        let cache = TranslationCache::new();
        let lift = crate::memory::LiftSource::new(&mem);
        lift.watch(0x3000, 4);
        assert!(cache.try_begin_tier_up(k(0x1000)));
        cache
            .prepare_tier_up(
                k(0x1000),
                vec![(0x3000, 4)],
                cache.publication_generation(),
                |_| mem.mark_code(0x3000, 4),
            )
            .unwrap();
        cache.abandon_tier_up(k(0x1000), &mem);
        assert_eq!(cache.tier_pending_len(), 0);
        assert_eq!(cache.memory_stats().coverage_index_bytes, 0);
        assert!(mem.is_code_page(3));
        drop(lift);
        assert!(!mem.is_code_page(3));
    }

    #[test]
    fn retiring_request_tags_preserves_other_owners() {
        let mem = crate::Memory::new(crate::MemoryModel::Flat { size: 0x6000 });
        let cache = TranslationCache::new();
        let source = vec![(0x3000, 4), (0x4000, 4)];
        for key in [k(0x1000), k(0x2000)] {
            assert!(cache.try_begin_tier_up(key));
            cache
                .prepare_tier_up(key, source.clone(), cache.publication_generation(), |sp| {
                    for &(start, len) in sp {
                        mem.mark_code(start, len);
                    }
                })
                .unwrap();
        }
        cache.end_tier_up(k(0x1000));
        cache.release_source_tags(&mem, &source);
        assert!(mem.is_code_page(3)); // the other registered request
        cache.insert(k(0x4000), compiled(), vec![(0x4000, 4)], |_| {
            mem.mark_code(0x4000, 4)
        });
        cache.end_tier_up(k(0x2000));
        cache.release_source_tags(&mem, &source);
        assert!(!mem.is_code_page(3));
        assert!(mem.is_code_page(4)); // a cached owner on the same page
    }

    #[test]
    fn byte_overlap_keeps_other_modes_and_crossing_page_tags() {
        let c = TranslationCache::new();
        let crossing = k(0x1ffe);
        let modes = [CpuMode::Long64, CpuMode::Compat32, CpuMode::Real16];
        c.insert(crossing, compiled(), vec![(0x1ffe, 4)], |_| {});
        for mode in modes {
            for mxcsr in [0, 0x2000] {
                let key = BlockKey::with_mxcsr(0x2100, mode, mxcsr);
                c.insert(key, compiled(), vec![(0x2100, 8)], |_| {});
            }
        }
        let epoch = c.epoch();
        assert!(c
            .invalidate_overlapping(0x2f00, 0x2f01, || panic!("live page"))
            .is_empty());
        assert_eq!(c.epoch(), epoch);
        assert_eq!(
            c.invalidate_overlapping(0x2000, 0x2001, || panic!("live page")),
            vec![crossing]
        );
        let spans = c.spans.read().unwrap();
        assert!(!spans.cached.pages.contains_key(&1));
        assert_eq!(spans.cached.pages[&2].entries.len(), 6);
        drop(spans);
        let victims = c.invalidate_overlapping(0x2107, 0x2108, || {});
        assert_eq!(victims.len(), 6);
        assert!(c.spans.read().unwrap().cached.pages.is_empty());
    }

    #[test]
    fn replacement_and_region_upgrade_update_every_page() {
        let c = TranslationCache::new();
        let key = k(0x1000);
        c.insert(key, compiled(), vec![(0x1000, 4), (0x3ffe, 4)], |_| {});
        c.insert(key, compiled(), vec![(0x5000, 2)], |_| {});
        assert!(c.invalidate_overlapping(0x1000, 0x5000, || {}).is_empty());
        assert!(c.upgrade(key, compiled(), (0x6000, 2), c.publication_generation()));
        assert!(c.invalidate_overlapping(0x5000, 0x6000, || {}).is_empty());
        assert!(c.upgrade_region(
            key,
            compiled(),
            vec![(0x7fff, 2), (0xa000, 4)],
            c.publication_generation(),
            |_| {}
        ));
        assert!(c.invalidate_overlapping(0x6000, 0x7000, || {}).is_empty());
        assert_eq!(c.invalidate_overlapping(0x8000, 0x8001, || {}), vec![key]);
        assert!(c.spans.read().unwrap().cached.pages.is_empty());
        c.insert(key, compiled(), vec![(0x1000, 4), (0xffff_0000, 4)], |_| {});
        assert_eq!(c.invalidate_overlapping(0, u64::MAX, || {}), vec![key]);
        assert!(c.spans.read().unwrap().cached.pages.is_empty());
    }

    /// No race: a tier-up whose generation still matches commits, and the block
    /// stays invalidatable (its span is present).
    #[test]
    fn tier_up_commits_and_keeps_span() {
        let c = TranslationCache::new();
        c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
        let e = c.publication_generation();
        assert!(c.upgrade(k(0x1000), compiled(), (0x1000, 4), e));
        // A later write to the block's page must still find it via its span.
        assert_eq!(
            c.invalidate_overlapping(0x1000, 0x1004, || {}),
            vec![k(0x1000)]
        );
    }

    /// An `invalidate_overlapping` drops the unit between the tier-up's generation
    /// snapshot and its `upgrade`. `upgrade` must reject
    /// the stale compile rather than resurrect a spanless — permanently
    /// uninvalidatable — block.
    #[test]
    fn tier_up_rejected_when_invalidated_mid_upgrade() {
        let c = TranslationCache::new();
        c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
        let e = c.publication_generation(); // snapshot BEFORE the racing invalidation

        // Concurrent SMC drop: removes the unit and bumps the epoch.
        assert_eq!(
            c.invalidate_overlapping(0x1000, 0x1004, || {}),
            vec![k(0x1000)]
        );
        assert!(c.get(k(0x1000)).is_none(), "invalidation dropped the block");

        // The stale tier-up now tries to commit with the pre-drop generation.
        assert!(
            !c.upgrade(k(0x1000), compiled(), (0x1000, 4), e),
            "upgrade must reject a compile the SMC drop raced past"
        );
        assert!(
            c.get(k(0x1000)).is_none(),
            "must not resurrect the block (a spanless entry would be permanent)"
        );
    }

    /// The background tier-up in-flight set. A pc is claimable
    /// once; a second claim while pending is rejected (no double-submit); `end_tier_up`
    /// releases it and is idempotent.
    #[test]
    fn tier_pending_set_transitions() {
        let c = TranslationCache::new();

        assert!(c.try_begin_tier_up(k(0x1000)), "first claim owns the slot");
        assert!(
            !c.try_begin_tier_up(k(0x1000)),
            "double-begin rejected while pending"
        );

        c.end_tier_up(k(0x1000));
        assert!(c.try_begin_tier_up(k(0x1000)), "claimable again after end");

        // Idempotent: extra ends are harmless, and a distinct pc is independent.
        c.end_tier_up(k(0x1000));
        c.end_tier_up(k(0x1000));
        assert!(
            c.try_begin_tier_up(k(0x1000)),
            "still claimable after double-end"
        );
        assert!(
            c.try_begin_tier_up(k(0x2000)),
            "a different pc has its own slot"
        );
        c.end_tier_up(k(0x1000));
        c.end_tier_up(k(0x2000));
    }

    /// A canceled request retains its slot until completion, so re-lifting cannot
    /// enqueue duplicate work while the old compile is still running.
    #[test]
    fn invalidate_retains_pending_marker_until_completion() {
        let c = TranslationCache::new();
        c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
        assert!(c.try_begin_tier_up(k(0x1000)), "claim the in-flight slot");

        assert_eq!(
            c.invalidate_overlapping(0x1000, 0x1004, || {}),
            vec![k(0x1000)]
        );

        assert!(
            !c.try_begin_tier_up(k(0x1000)),
            "canceled request still owns the slot"
        );
        c.end_tier_up(k(0x1000));
        assert!(c.try_begin_tier_up(k(0x1000)));
    }

    /// The background tier-up "fires" counters start at zero and count monotonically.
    #[test]
    fn tier_bg_counters_count() {
        let c = TranslationCache::new();
        assert_eq!((c.tier_bg_published(), c.tier_bg_rejected()), (0, 0));
        c.record_tier_bg_published();
        c.record_tier_bg_published();
        c.record_tier_bg_rejected();
        assert_eq!((c.tier_bg_published(), c.tier_bg_rejected()), (2, 1));
    }

    /// §17.4: the block key carries the decode mode, so the same guest address holds
    /// **distinct** translations under Long64 vs Compat32 — they never alias.
    #[test]
    fn same_addr_distinct_entry_per_mode() {
        let c = TranslationCache::new();
        let long = BlockKey::new(0x1000, CpuMode::Long64);
        let compat = BlockKey::new(0x1000, CpuMode::Compat32);
        assert_ne!(long, compat);

        c.insert(long, compiled(), vec![(0x1000, 4)], |_| {});
        assert!(c.get(long).is_some(), "the Long64 translation is present");
        assert!(
            c.get(compat).is_none(),
            "the same address in Compat32 is a distinct, absent key"
        );

        c.insert(compat, compiled(), vec![(0x1000, 4)], |_| {});
        assert!(
            c.get(long).is_some() && c.get(compat).is_some(),
            "both modes coexist at one address"
        );

        // SMC to the page is address-scoped: it drops both mode's translations.
        let victims = c.invalidate_overlapping(0x1000, 0x1004, || {});
        assert_eq!(victims.len(), 2, "SMC drops every mode at the address");
        assert!(c.get(long).is_none() && c.get(compat).is_none());
    }

    /// `insert` tags the page and `invalidate_overlapping` clears it, both
    /// through their callbacks under the spans lock — so an insert's mark and an SMC
    /// drop's clear can't interleave and wipe a live block's tag.
    #[test]
    fn insert_marks_and_invalidate_clears_page_tag() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        let c = TranslationCache::new();
        let tag = AtomicBool::new(false);
        c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {
            tag.store(true, Relaxed)
        });
        assert!(tag.load(Relaxed), "insert tagged the page");
        let v = c.invalidate_overlapping(0x1000, 0x2000, || tag.store(false, Relaxed));
        assert_eq!(v, vec![k(0x1000)]);
        assert!(!tag.load(Relaxed), "invalidate cleared the page tag");
    }

    /// An entry resolved before an invalidation must NOT be published after it (R1).
    ///
    /// This is the deterministic half of the link/IBTC race. The real interleaving —
    /// vcpu A between `resolve` and its slot store while vcpu B drops the translation —
    /// cannot be forced from a test without a hook in the dispatcher that the core does
    /// not have and should not grow for this. What CAN be pinned exactly is the rule the
    /// dispatcher hands the decision to, and that is what this does: publish with a
    /// stale epoch and it must be refused, with the closure never run.
    #[test]
    fn a_publish_from_a_stale_epoch_is_refused() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
        let c = TranslationCache::new();
        c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});

        // What a vcpu snapshots before calling `resolve`.
        let since = c.epoch();

        // ...and what another vcpu does while it resolves. Only a real drop bumps the
        // epoch, so this also checks that the guard keys off invalidation rather than
        // off any cache activity.
        let v = c.invalidate_overlapping(0x1000, 0x2000, || {});
        assert_eq!(v, vec![k(0x1000)], "the drop must produce a victim");
        assert_ne!(c.epoch(), since, "a real drop moves the epoch");

        let published = AtomicBool::new(false);
        assert!(
            !c.publish_if_current(since, || published.store(true, Relaxed)),
            "a stale publish must be refused"
        );
        assert!(
            !published.load(Relaxed),
            "refused means the slot store never ran — reporting false after publishing \
             would leave the stale pointer in the slot, which is the whole defect"
        );

        // The current epoch still publishes, so the guard is a gate and not a wall.
        assert!(c.publish_if_current(c.epoch(), || published.store(true, Relaxed)));
        assert!(published.load(Relaxed));
    }

    /// A write to a page with no translations must not move the epoch, or every data
    /// store would make every in-flight link publish spuriously fail.
    #[test]
    fn a_write_with_no_victims_leaves_the_epoch_alone() {
        let c = TranslationCache::new();
        c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
        let since = c.epoch();
        let v = c.invalidate_overlapping(0x9000, 0xa000, || {});
        assert!(v.is_empty());
        assert_eq!(c.epoch(), since);
        assert!(c.publish_if_current(since, || {}));
    }

    fn pending_region(c: &TranslationCache) -> u64 {
        let ir = Arc::new(IrBlock {
            legacy_context: None,
            mode: CpuMode::Long64,
            guest_start: 0x1000,
            guest_len: 4,
            icount: 1,
            temp_count: 0,
            ops: Vec::new(),
            link_exit: false,
        });
        c.insert(
            k(0x1000),
            CachedBlock::Interpreted(ir),
            vec![(0x1000, 4)],
            |_| {},
        );
        let generation = c.publication_generation();
        assert!(c.try_begin_tier_up(k(0x1000)));
        c.prepare_tier_up(
            k(0x1000),
            vec![(0x1000, 4), (0x3000, 4)],
            generation,
            |_| {},
        )
        .unwrap()
    }

    #[test]
    fn deterministic_failure_stays_suppressed_until_any_source_is_invalidated() {
        for reason in [
            crate::CompileFailureReason::DescriptorLimit,
            crate::CompileFailureReason::OtherBackendError,
        ] {
            for (lo, hi) in [(0x1001, 0x1002), (0x3001, 0x3002)] {
                let c = TranslationCache::new();
                let id = pending_region(&c);
                let interpreted = c.get(k(0x1000)).unwrap();
                assert!(!c.publish_tier_up(
                    k(0x1000),
                    interpreted,
                    Some(reason),
                    id,
                    |spans| assert_eq!(spans.len(), 2)
                ));
                assert_eq!(c.tier_pending_len(), 0);
                for _ in 0..32 {
                    assert!(!c.try_begin_tier_up(k(0x1000)));
                }
                let stats = c.memory_stats();
                assert_eq!(stats.tier_bg_interpreter_only, 1);
                assert_eq!(stats.tier_bg_interpreter_only_skipped, 32);
                assert_eq!(stats.tier_bg_rejected_compile_failed, 1);
                assert_eq!(
                    stats.tier_bg_failed_descriptor_limit + stats.tier_bg_failed_other_backend,
                    1
                );
                assert!(c.invalidate_overlapping(0x3800, 0x3801, || {}).is_empty());
                assert!(!c.try_begin_tier_up(k(0x1000)));
                assert_eq!(c.invalidate_overlapping(lo, hi, || {}), vec![k(0x1000)]);
                assert!(c.try_begin_tier_up(k(0x1000)));
            }
        }
    }

    #[test]
    fn stale_failure_cannot_suppress_new_bytes() {
        let c = TranslationCache::new();
        let id = pending_region(&c);
        c.invalidate_overlapping(0x3000, 0x3001, || {});
        let interpreted = c.get(k(0x1000)).unwrap();
        assert!(!c.publish_tier_up(
            k(0x1000),
            interpreted,
            Some(crate::CompileFailureReason::DescriptorLimit),
            id,
            |_| panic!("stale failure")
        ));
        assert!(c.try_begin_tier_up(k(0x1000)));
        assert_eq!(c.memory_stats().tier_bg_interpreter_only, 0);
        assert_eq!(c.memory_stats().tier_bg_rejected_generation, 1);
    }

    #[test]
    fn superseded_failure_cannot_suppress_a_newer_pending_request() {
        let c = TranslationCache::new();
        let old = pending_region(&c);
        let interpreted = c.get(k(0x1000)).unwrap();
        c.end_tier_up(k(0x1000));
        let new = pending_region(&c);
        assert!(!c.publish_tier_up(
            k(0x1000),
            interpreted,
            Some(crate::CompileFailureReason::DescriptorLimit),
            old,
            |_| panic!("superseded failure")
        ));
        assert_eq!(c.tier_pending_len(), 1);
        assert_eq!(c.memory_stats().tier_bg_interpreter_only, 0);
        assert_eq!(c.memory_stats().tier_bg_superseded, 1);
        assert!(c.publish_tier_up(k(0x1000), compiled(), None, new, |_| {}));
    }

    #[test]
    fn unclassified_failure_is_counted_without_permanent_suppression() {
        let c = TranslationCache::new();
        let id = pending_region(&c);
        let interpreted = c.get(k(0x1000)).unwrap();
        assert!(!c.publish_tier_up(k(0x1000), interpreted, None, id, |_| {}));
        assert_eq!(c.memory_stats().tier_bg_failed_other_backend, 1);
        assert_eq!(c.memory_stats().tier_bg_interpreter_only, 0);
        assert!(c.try_begin_tier_up(k(0x1000)));
        c.end_tier_up(k(0x1000));
        let id = pending_region(&c);
        let interpreted = c.get(k(0x1000)).unwrap();
        assert!(!c.publish_tier_up(
            k(0x1000),
            interpreted,
            Some(crate::CompileFailureReason::Unclassified),
            id,
            |_| {}
        ));
        assert_eq!(c.memory_stats().tier_bg_failed_other_backend, 2);
        assert_eq!(c.memory_stats().tier_bg_interpreter_only, 0);
        assert!(c.try_begin_tier_up(k(0x1000)));
    }

    #[test]
    fn pending_sources_cancel_only_on_overlap() {
        for (lo, hi, publish) in [
            (0x1800, 0x1801, true),
            (0x3800, 0x3801, true),
            (0x1003, 0x1004, false),
            (0x3001, 0x3002, false),
        ] {
            let c = TranslationCache::new();
            let id = pending_region(&c);
            c.invalidate_overlapping(lo, hi, || {});
            assert_eq!(c.tier_pending_len(), 1);
            assert!(!c.try_begin_tier_up(k(0x1000)));
            assert_eq!(
                c.publish_tier_up(k(0x1000), compiled(), None, id, |_| {}),
                publish
            );
            assert_eq!(c.tier_pending_len(), 0);
            assert_eq!(
                c.memory_stats().tier_bg_rejected_generation,
                u64::from(!publish)
            );
        }
    }

    #[test]
    fn pending_uncached_successor_preserves_page_tracking() {
        let c = TranslationCache::new();
        let id = pending_region(&c);
        c.invalidate_overlapping(0x3800, 0x3801, || {
            panic!("pending successor needs its page tag")
        });
        c.invalidate_child_written(0x3000, 0x4000, || {});
        assert!(!c.publish_tier_up(k(0x1000), compiled(), None, id, |_| panic!("canceled")));
        assert_eq!(c.memory_stats().tier_bg_rejected_generation, 1);
    }

    #[test]
    fn old_completion_does_not_release_new_request() {
        let c = TranslationCache::new();
        let old = pending_region(&c);
        c.end_tier_up(k(0x1000));
        let new = pending_region(&c);
        assert_ne!(old, new);
        assert!(!c.publish_tier_up(k(0x1000), compiled(), None, old, |_| panic!("superseded")));
        assert_eq!(c.tier_pending_len(), 1);
        assert!(c.publish_tier_up(k(0x1000), compiled(), None, new, |_| {}));
        assert_eq!(c.memory_stats().tier_bg_superseded, 1);
        assert_eq!(c.tier_pending_len(), 0);
    }

    #[test]
    fn invalidation_before_slot_claim_prevents_registration_by_generation() {
        let c = TranslationCache::new();
        let generation = c.publication_generation();
        let source_spans = vec![(0x1000, 4), (0x3000, 4)];
        let epoch = c.epoch();

        // No pending slot exists for invalidation to cancel during the source read.
        c.invalidate_overlapping(0x3000, 0x3001, || {});
        assert_eq!(c.epoch(), epoch);
        assert_ne!(c.publication_generation(), generation);
        assert!(c.try_begin_tier_up(k(0x1000)));
        assert!(!c.spans.read().unwrap().pending[&k(0x1000)].cancelled);
        assert!(c
            .prepare_tier_up(k(0x1000), source_spans, generation, |_| {})
            .is_none());
        c.end_tier_up(k(0x1000));
        assert_eq!(c.tier_pending_len(), 0);
    }

    #[test]
    fn invalidation_during_source_read_prevents_registration() {
        let c = TranslationCache::new();
        let generation = c.publication_generation();
        assert!(c.try_begin_tier_up(k(0x1000)));
        c.invalidate_overlapping(0x3000, 0x3001, || {});
        assert!(c
            .prepare_tier_up(
                k(0x1000),
                vec![(0x1000, 4), (0x3000, 4)],
                generation,
                |_| panic!("stale source")
            )
            .is_none());
        c.end_tier_up(k(0x1000));
        assert_eq!(c.tier_pending_len(), 0);
    }
    /// The byte images the Machine units and the Machine requests own.
    fn machine_images(
        cache: &TranslationCache,
    ) -> (
        MachineMap<Arc<MachineLiftImage>>,
        Vec<Arc<MachineLiftImage>>,
    ) {
        let spans = cache.spans.read().unwrap();
        let requests = spans.machine.as_ref().map_or(Vec::new(), |machine| {
            machine
                .pending
                .values()
                .filter_map(|request| request.image.clone())
                .collect()
        });
        let units = cache
            .machine
            .get()
            .map_or(MachineMap::default(), |machine| {
                machine
                    .map
                    .read()
                    .unwrap()
                    .iter()
                    .filter_map(|(key, unit)| Some((*key, unit.image.clone()?)))
                    .collect()
            });
        (units, requests)
    }

    fn machine_key_for_test(pc: u64) -> MachineBlockKey {
        MachineBlockKey {
            physical_pc: pc,
            decode_ip: pc as u32,
            model_semantics_id: 1,
            flags: 0,
            mxcsr_mode: 0,
            guest_len: 3,
            icount: 2,
            code_segment: (0, 0, 0),
        }
    }

    fn machine_ir(key: MachineBlockKey) -> Arc<IrBlock> {
        Arc::new(IrBlock {
            ops: Vec::new(),
            guest_start: u64::from(key.decode_ip),
            guest_len: key.guest_len,
            icount: key.icount,
            temp_count: 0,
            mode: CpuMode::Compat32,
            legacy_context: None,
            link_exit: false,
        })
    }

    fn machine_publication(
        cache: &TranslationCache,
        key: MachineBlockKey,
        bytes: &[u8],
    ) -> CompiledPtr {
        let ir = machine_ir(key);
        let _owner = &ir;
        let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), bytes.to_vec());
        let id = cache
            .begin_machine_tier_up(
                key,
                cache.proof_generation(),
                vec![(key.physical_pc, key.guest_len)],
                _image_ir.as_ref(),
                None,
                |_| {},
            )
            .unwrap();
        let entry = cache
            .code_lifetime()
            .register(
                CompiledPtr::new((key.physical_pc + 0x100000) as *const u8),
                64,
            )
            .entry();
        assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
        cache.machine_request(id);
        entry
    }

    fn suspended_request(
        cache: &TranslationCache,
        key: MachineBlockKey,
    ) -> (CompiledPtr, Arc<MachineLiftImage>, u64) {
        let entry = machine_publication(cache, key, &[0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(key.physical_pc, key.physical_pc + 1, |_| {});
        let image = cache
            .machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd])
            .unwrap();
        let id = cache
            .begin_machine_tier_up(
                key,
                cache.proof_generation(),
                vec![(key.physical_pc, key.guest_len)],
                Some(&image),
                None,
                |_| {},
            )
            .unwrap();
        (entry, image, id)
    }

    #[test]
    fn differing_live_field_sets_keep_the_units_original_baked_coverage() {
        // Revalidation may retain either lowering. Only the old lowering's
        // baked bytes authorize it: promoted fields still covered by old code
        // cannot be absorbed; old live reads remain live after field demotion.
        for old_live in [false, true] {
            for fresh_live in [false, true] {
                for changed in [false, true] {
                    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
                    let cache = TranslationCache::with_code_lifetime(Some(lifetime));
                    let key = machine_key_for_test(0x1000);
                    let original = cache
                        .machine_lift_image(key, cache.proof_generation(), vec![0x40, 1, 0xfd])
                        .unwrap();
                    let coverage = if old_live {
                        vec![(0x1000, 1), (0x1002, 1)]
                    } else {
                        vec![(0x1000, 3)]
                    };
                    let id = cache
                        .begin_machine_tier_up(
                            key,
                            cache.proof_generation(),
                            coverage.clone(),
                            Some(&original),
                            None,
                            |_| {},
                        )
                        .unwrap();
                    let entry = cache
                        .code_lifetime()
                        .register(CompiledPtr::new(0x200000 as *const u8), 64)
                        .entry();
                    assert!(cache.publish_machine(
                        key,
                        CachedBlock::Compiled { entry },
                        None,
                        id,
                        |_| {}
                    ));
                    assert_eq!(cache.absorb_written(0x1001, 0x1002), old_live);
                    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
                    let mut ir = (*machine_ir(key)).clone();
                    if fresh_live {
                        ir.ops
                            .push(crate::IrOp::Legacy(crate::legacy::LegacyOp::LiveField {
                                dst: 0,
                                bus: 0x1001,
                                bytes: 1,
                                extend: 0,
                            }));
                    }
                    let fresh = cache
                        .machine_lift_image(
                            key,
                            cache.proof_generation(),
                            vec![0x40, if changed { 2 } else { 1 }, 0xfd],
                        )
                        .unwrap();
                    let found = cache.revalidate_machine_unit(
                        &key,
                        cache.proof_generation(),
                        &ir,
                        Some(&fresh),
                        |_| {},
                    );
                    assert_eq!(
                        found.is_some(),
                        old_live || !changed,
                        "old_live={old_live} fresh_live={fresh_live} changed={changed}"
                    );
                    if found.is_some() {
                        assert_eq!(
                            cache
                                .spans
                                .read()
                                .unwrap()
                                .machine
                                .as_ref()
                                .unwrap()
                                .cached
                                .units[&key],
                            coverage
                        );
                        assert_eq!(cache.absorb_written(0x1001, 0x1002), old_live);
                    }
                    cache.invalidate_overlapping(0, u64::MAX, || {});
                    assert_eq!(cache.memory_stats().compiled_entries, 0);
                    assert_eq!(cache.memory_stats().region_entries, 0);
                }
            }
        }
    }

    /// A unit that reads a field live owns the block it was compiled from,
    /// as suspect too: its target takes that block whatever lift fills the
    /// slot. Retirement, cancellation, abandonment, rejection, a cleared
    /// cache and teardown each release it and its charge.
    #[test]
    fn a_live_field_unit_gives_its_targets_its_own_block_until_it_retires() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let key = machine_key_for_test(0x1000);
        let other = machine_key_for_test(0x1010);
        let live = machine_ir(key);
        let weight = ir_weight(&live);
        let sources = vec![(0x1000, 1), (0x1002, 1)];
        let charged = |cache: &TranslationCache| {
            let (units, requests) = machine_images(cache);
            let images: usize = units
                .values()
                .chain(&requests)
                .map(|image| image.weight())
                .sum();
            let spans = cache.spans.read().unwrap();
            spans.machine.as_ref().unwrap().snapshot_bytes - images as u64
        };
        let request = |cache: &TranslationCache| {
            let image =
                cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 1, 0xfd]);
            let id = cache
                .begin_machine_tier_up(
                    key,
                    cache.proof_generation(),
                    sources.clone(),
                    image.as_ref(),
                    Some(&live),
                    |_| {},
                )
                .unwrap();
            assert_eq!((Arc::strong_count(&live), charged(cache)), (2, weight));
            id
        };
        let released = |cache: &TranslationCache| {
            assert_eq!((Arc::strong_count(&live), charged(cache)), (1, 0));
        };
        let start = std::cell::Cell::new(0x300000usize);
        let publish = |cache: &TranslationCache, id| {
            start.set(start.get() + 64);
            let entry = lifetime
                .register(CompiledPtr::new(start.get() as *const u8), 64)
                .entry();
            let block = CachedBlock::Compiled { entry };
            let published = cache.publish_machine(key, block, None, id, |_| {});
            cache.machine_request(id);
            (entry, published)
        };
        let slots = std::cell::RefCell::new(Vec::new());
        let fill = |cache: &TranslationCache, key, entry, lookup: &Arc<IrBlock>| {
            let edge = crate::code_lifetime::MachineEdge {
                flags: 0,
                edge: 0,
                code_segment: (0, 0, 0),
                mxcsr_mode: 0,
            };
            let slot = Arc::new(AtomicU64::new(0));
            lifetime.register_slot(&slot);
            slots.borrow_mut().push(slot.clone());
            let address = Arc::as_ptr(&slot) as u64;
            // SAFETY: `slots` keeps the slot to the end of the test.
            let filled = unsafe {
                cache.publish_machine_target_if_current(
                    cache.epoch(),
                    key,
                    entry,
                    lookup,
                    edge,
                    address,
                )
            };
            let stored = slot.load(Ordering::Acquire) as *const crate::code_lifetime::MachineTarget;
            // SAFETY: a stored descriptor is live in this epoch.
            let stored = unsafe { stored.as_ref() }.map(|target| target.ir().clone());
            assert_eq!(filled, stored.is_some());
            stored
        };
        // A published unit, then a suspect one that a fresh lift revives.
        let (entry, published) = publish(&cache, request(&cache));
        assert!(published);
        let baked = machine_ir(key);
        assert!(Arc::ptr_eq(
            &fill(&cache, &key, entry, &baked).unwrap(),
            &live
        ));
        assert!(fill(&cache, &other, entry, &baked).is_none(), "not its key");
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        assert!(fill(&cache, &key, entry, &baked).is_none(), "suspect");
        assert_eq!(charged(&cache), weight);
        let image = cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 2, 0xfd]);
        assert!(cache
            .revalidate_machine_unit(
                &key,
                cache.proof_generation(),
                &baked,
                image.as_ref(),
                |_| {}
            )
            .is_some());
        assert!(Arc::ptr_eq(
            &fill(&cache, &key, entry, &baked).unwrap(),
            &live
        ));
        // Retired: the descriptors hold it until grace.
        cache.invalidate_overlapping(0x1000, 0x1001, || {});
        lifetime.collect_ibtc_descriptors();
        released(&cache);
        // A unit that bakes every byte takes the block of the filling turn.
        let baker = machine_publication(&cache, other, &[0x40, 0xeb, 0xfd]);
        let lookup = machine_ir(other);
        assert!(Arc::ptr_eq(
            &fill(&cache, &other, baker, &lookup).unwrap(),
            &lookup
        ));
        // Cancelled by a store, abandoned, refused as already published.
        let id = request(&cache);
        cache.invalidate_written_recorded(0x1002, 0x1003, |_| {});
        released(&cache);
        assert!(!publish(&cache, id).1);
        let id = request(&cache);
        cache.machine_request(id);
        cache.abandon_machine_tier_up(
            key,
            &crate::Memory::new(crate::MemoryModel::Flat { size: 0x2000 }),
        );
        released(&cache);
        let (_, published) = publish(&cache, request(&cache));
        assert!(published);
        let id = cache
            .begin_machine_tier_up(
                key,
                cache.proof_generation(),
                sources.clone(),
                None,
                Some(&live),
                |_| {},
            )
            .unwrap();
        assert_eq!((Arc::strong_count(&live), charged(&cache)), (3, 2 * weight));
        assert!(!publish(&cache, id).1);
        assert_eq!((Arc::strong_count(&live), charged(&cache)), (2, weight));
        // A cleared cache and a dropped one.
        cache.invalidate_overlapping(0, u64::MAX, || {});
        released(&cache);
        assert!(publish(&cache, request(&cache)).1);
        drop(cache);
        assert_eq!(Arc::strong_count(&live), 1);
    }

    #[test]
    fn absorbed_writes_retire_only_the_suspects_that_bake_them() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let a = machine_key_for_test(0x1000);
        let b = machine_key_for_test(0x1020);
        let old = machine_publication(&cache, a, &[0x40, 1, 0xfd]);
        let other = machine_publication(&cache, b, &[0x40, 1, 0xfd]);
        cache.invalidate_written_recorded(0x1000, 0x1021, |_| {});
        let before = cache.proof_generation();
        assert!(cache.absorb_written(0x1001, 0x1002));
        assert_eq!(cache.proof_generation(), before);
        assert!(cache.registered_machine_unit(&a).is_none());
        assert!(cache
            .spans
            .read()
            .unwrap()
            .machine
            .as_ref()
            .unwrap()
            .suspect
            .units
            .contains_key(&b));
        let image = cache.machine_lift_image(b, before, vec![0x40, 1, 0xfd]);
        assert_eq!(
            cache
                .revalidate_machine_unit(&b, before, &machine_ir(b), image.as_ref(), |_| {})
                .map(|e| e.generation()),
            Some(other.generation())
        );
        let mut participant = lifetime.participant();
        assert!(!participant.enter().admits(old));
        cache.invalidate_overlapping(0, u64::MAX, || {});
        assert_eq!(cache.memory_stats().compiled_entries, 0);
    }

    fn at(slot: &Arc<AtomicU64>) -> u64 {
        Arc::as_ptr(slot) as u64
    }

    #[test]
    fn a_suspended_or_retired_unit_visits_only_its_own_slots() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let mut units = Vec::new();
        for index in 0..256u64 {
            let key = machine_key_for_test(0x10000 + index * 0x1000);
            let entry = machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
            let slots: Vec<_> = (0..index % 4)
                .map(|_| {
                    let slot = Arc::new(AtomicU64::new(0));
                    lifetime.register_slot(&slot);
                    // SAFETY: a live registered slot.
                    assert!(unsafe {
                        cache.publish_link_if_current(lifetime.epoch(), entry, at(&slot))
                    });
                    slot
                })
                .collect();
            units.push((key, entry, slots));
        }
        for victim in [3usize, 4, 5, 6, 7] {
            let (key, entry, slots) = &units[victim];
            let (visits, passes, epoch) = (
                lifetime.slot_visits_for_test(),
                lifetime.slot_clear_passes_for_test(),
                lifetime.epoch(),
            );
            if victim == 7 {
                cache.invalidate_overlapping(key.physical_pc, key.physical_pc + 1, || {});
            } else {
                cache.invalidate_written_recorded(key.physical_pc, key.physical_pc + 1, |_| {});
            }
            assert_eq!(lifetime.slot_visits_for_test() - visits, slots.len() as u64);
            assert_eq!(lifetime.slot_clear_passes_for_test(), passes);
            assert_eq!(lifetime.epoch(), epoch + 1);
            assert!(slots.iter().all(|slot| slot.load(Ordering::SeqCst) == 0));
            for slot in slots {
                // SAFETY: a live registered slot.
                assert!(!unsafe {
                    cache.publish_link_if_current(lifetime.epoch(), *entry, at(slot))
                });
            }
        }
        for (index, (_, entry, slots)) in units.iter().enumerate() {
            if !(3..=7).contains(&index) {
                assert!(slots
                    .iter()
                    .all(|slot| slot.load(Ordering::SeqCst) == entry.0 as u64));
            }
        }
        lifetime.check_slots_for_test();
    }

    #[test]
    fn machine_key_hash_covers_every_compared_field() {
        use std::hash::BuildHasher;
        let hasher = MachineHasher::default();
        let base = machine_key_for_test(0x1000);
        let edits: [fn(&mut MachineBlockKey); 10] = [
            |k| k.physical_pc ^= 1 << 12,
            |k| k.decode_ip ^= 1,
            |k| k.model_semantics_id ^= 1,
            |k| k.flags ^= 1 << 13,
            |k| k.mxcsr_mode ^= 1 << 13,
            |k| k.guest_len += 1,
            |k| k.icount += 1,
            |k| k.code_segment.0 ^= 1 << 31,
            |k| k.code_segment.1 ^= 1,
            |k| k.code_segment.2 ^= 1 << 15,
        ];
        for edit in edits {
            let mut key = base;
            edit(&mut key);
            assert_ne!(key, base);
            assert_ne!(hasher.hash_one(key), hasher.hash_one(base));
        }
        // Page-aligned, dense and segment-shifted keys spread over the buckets.
        for stride in [1, 3, 16, 4096] {
            let mut buckets = [0; 4096];
            let mut hashes = HashSet::new();
            for i in 0..4096u64 {
                let mut key = base;
                key.physical_pc = 0x10000 + i * stride;
                key.decode_ip = (key.physical_pc as u32).wrapping_add(0x8000_0000);
                let hash = hasher.hash_one(key);
                assert!(hashes.insert(hash));
                buckets[hash as usize & 4095] += 1;
            }
            assert!(buckets.iter().filter(|&&n| n != 0).count() > 2300);
            assert!(buckets.into_iter().max().unwrap() < 12);
        }
    }

    #[test]
    fn bulk_machine_drops_clear_slots_once() {
        for count in [32, MACHINE_SUSPECT_CAP + 8] {
            for store in [false, true] {
                let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
                let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
                let mut slots = Vec::new();
                for index in 0..count {
                    let key = machine_key_for_test(0x10000 + index as u64 * 16);
                    machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
                    let slot = Arc::new(AtomicU64::new(1));
                    lifetime.register_slot(&slot);
                    slots.push(slot);
                }
                let passes = lifetime.slot_clear_passes_for_test();
                let epoch = lifetime.epoch();
                if store {
                    cache.invalidate_written_recorded(0x10000, 0x10000 + count as u64 * 16, |_| {});
                } else {
                    cache.invalidate_overlapping(0x10000, 0x10000 + count as u64 * 16, || {});
                }
                assert_eq!(lifetime.slot_clear_passes_for_test() - passes, 1);
                assert_eq!(lifetime.epoch() - epoch, 1);
                assert!(slots.iter().all(|slot| slot.load(Ordering::Relaxed) == 0));
                if store {
                    let passes = lifetime.slot_clear_passes_for_test();
                    cache.invalidate_overlapping(0x10000, 0x10000 + count as u64 * 16, || {});
                    assert_eq!(lifetime.slot_clear_passes_for_test() - passes, 1);
                }
                assert_eq!(cache.memory_stats().compiled_entries, 0);
                assert!(lifetime.live_units().is_empty());
            }
        }
    }

    #[test]
    fn absorbed_fields_retire_many_model_variants_with_one_epoch_advance() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let mut slots = Vec::new();
        for variant in 0..32 {
            let mut key = machine_key_for_test(0x10000);
            key.model_semantics_id = variant + 1;
            key.guest_len = 5;
            key.icount = 1;
            let generation = cache.proof_generation();
            let image = cache.machine_lift_image(key, generation, vec![0xb8, 1, 0, 0, 0]);
            let id = cache
                .begin_machine_tier_up(
                    key,
                    generation,
                    vec![(0x10000, 5)],
                    image.as_ref(),
                    None,
                    |_| {},
                )
                .unwrap();
            let entry = lifetime
                .register(CompiledPtr::new((0x100000 + variant * 64) as *const u8), 64)
                .entry();
            assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
            cache.machine_request(id);
            let slot = Arc::new(AtomicU64::new(0));
            lifetime.register_slot(&slot);
            // SAFETY: a live registered slot.
            assert!(unsafe { cache.publish_link_if_current(lifetime.epoch(), entry, at(&slot)) });
            slots.push(slot);
        }
        let passes = lifetime.slot_clear_passes_for_test();
        cache.invalidate_written_recorded(0x10001, 0x10002, |_| {});
        assert_eq!(lifetime.slot_clear_passes_for_test() - passes, 1);
        assert!(slots.iter().all(|slot| slot.load(Ordering::Relaxed) == 0));
        // Suspended units hold no slots: nothing is left to clear.
        let (passes, visits) = (
            lifetime.slot_clear_passes_for_test(),
            lifetime.slot_visits_for_test(),
        );
        let epoch = lifetime.epoch();
        assert!(cache.absorb_written(0x10001, 0x10002));
        assert_eq!(lifetime.slot_clear_passes_for_test(), passes);
        assert_eq!(lifetime.slot_visits_for_test(), visits);
        assert_eq!(lifetime.epoch(), epoch + 1);
        assert_eq!(cache.memory_stats().compiled_entries, 0);
        assert!(lifetime.live_units().is_empty());
    }

    #[test]
    fn an_old_lift_leaves_a_suspect_for_the_next_fresh_lift() {
        let cache = TranslationCache::new();
        let key = machine_key_for_test(0x1000);
        let entry = machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        let old = cache.proof_generation();
        let old_image = cache.machine_lift_image(key, old, vec![0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        assert!(cache
            .revalidate_machine_unit(&key, old, &machine_ir(key), old_image.as_ref(), |_| {})
            .is_none());
        assert_eq!(cache.memory_stats().compiled_entries, 1);
        let generation = cache.proof_generation();
        let fresh = cache.machine_lift_image(key, generation, vec![0x40, 0xeb, 0xfd]);
        assert_eq!(
            cache
                .revalidate_machine_unit(&key, generation, &machine_ir(key), fresh.as_ref(), |_| {})
                .unwrap()
                .generation(),
            entry.generation()
        );
    }

    #[test]
    fn rewrite_history_is_bounded_and_only_follows_compiled_store_drops() {
        let cache = TranslationCache::new();
        let key = machine_key_for_test(0x1000);
        assert!(!cache.machine_capture_wanted(key.physical_pc));
        machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(0x3000, 0x3001, |_| {});
        assert!(!cache.machine_capture_wanted(key.physical_pc));
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        assert!(cache.machine_capture_wanted(key.physical_pc));
        cache.invalidate_overlapping(0x3000, 0x4000, || {});
        assert!(cache.machine_capture_wanted(key.physical_pc));
        cache.invalidate_overlapping(0x1000, 0x2000, || {});
        assert!(!cache.machine_capture_wanted(key.physical_pc));
        let history = RewriteHistory::default();
        history.record(0x1000);
        // A direct-map collision forgets an old page; it grants no proof.
        let collision = (1u64 << 14) << 12;
        assert_eq!(
            RewriteHistory::slot(1),
            RewriteHistory::slot(collision >> 12)
        );
        history.record(collision);
        assert!(!history.contains(0x1000));
        assert!(history.contains(collision));
        history.forget(0x1000, 0x2000);
        assert!(history.contains(collision));
        history.record(0x3000);
        history.record(0x4000);
        history.record(0x5000);
        history.forget(0x3001, 0x5000);
        assert!(!history.contains(0x3000));
        assert!(!history.contains(0x4000));
        assert!(history.contains(0x5000));
        history.forget(0, u64::MAX);
        assert!(!history.contains(collision));
    }

    #[test]
    fn publication_replaces_a_suspect_atomically() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let key = machine_key_for_test(0x1000);
        let (old, _, id) = suspended_request(&cache, key);
        let next = lifetime
            .register(CompiledPtr::new(0x200000 as *const u8), 64)
            .entry();
        assert!(cache.publish_machine(
            key,
            CachedBlock::Compiled { entry: next },
            None,
            id,
            |_| {}
        ));
        let mut participant = lifetime.participant();
        let guard = participant.enter();
        assert!(!guard.admits(old));
        assert!(guard.admits(next));
        assert_eq!(cache.memory_stats().compiled_entries, 1);
        assert!(cache
            .spans
            .read()
            .unwrap()
            .machine
            .as_ref()
            .unwrap()
            .suspect
            .units
            .is_empty());
        drop(guard);
        cache.invalidate_overlapping(0, u64::MAX, || {});
        assert_eq!(cache.memory_stats().compiled_entries, 0);
        assert_eq!(lifetime.live_units().len(), 0);
    }

    #[test]
    fn reactivation_wins_over_an_inflight_replacement() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let key = machine_key_for_test(0x1000);
        let (old, image, id) = suspended_request(&cache, key);
        let next = lifetime
            .register(CompiledPtr::new(0x200000 as *const u8), 64)
            .entry();
        assert_eq!(
            cache
                .revalidate_machine_unit(
                    &key,
                    cache.proof_generation(),
                    &machine_ir(key),
                    Some(&image),
                    |_| {}
                )
                .map(|entry| entry.generation()),
            Some(old.generation())
        );
        assert!(!cache.publish_machine(
            key,
            CachedBlock::Compiled { entry: next },
            None,
            id,
            |_| {}
        ));
        let mut participant = lifetime.participant();
        let guard = participant.enter();
        assert!(guard.admits(old));
        assert!(!guard.admits(next));
        assert_eq!(cache.memory_stats().compiled_entries, 1);
        drop(guard);
        cache.invalidate_overlapping(0, u64::MAX, || {});
        assert_eq!(cache.memory_stats().compiled_entries, 0);
        assert_eq!(lifetime.live_units().len(), 0);
    }

    #[test]
    fn two_reactivations_share_one_publication() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = Arc::new(TranslationCache::with_code_lifetime(Some(lifetime.clone())));
        let key = machine_key_for_test(0x1000);
        let old = machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        let image = cache
            .machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd])
            .unwrap();
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let old_generation = old.generation();
        std::thread::scope(|scope| {
            let joins: Vec<_> = (0..2)
                .map(|_| {
                    let barrier = barrier.clone();
                    let cache = &cache;
                    let image = &image;
                    scope.spawn(move || {
                        barrier.wait();
                        assert_eq!(
                            cache
                                .revalidate_machine_unit(
                                    &key,
                                    cache.proof_generation(),
                                    &machine_ir(key),
                                    Some(image),
                                    |_| {}
                                )
                                .map(|entry| entry.generation()),
                            Some(old_generation)
                        );
                    })
                })
                .collect();
            for join in joins {
                join.join().unwrap();
            }
        });
        assert_eq!(cache.memory_stats().compiled_entries, 1);
        cache.invalidate_overlapping(0, u64::MAX, || {});
        assert_eq!(cache.memory_stats().compiled_entries, 0);
        assert_eq!(lifetime.live_units().len(), 0);
    }

    #[test]
    fn suspect_machine_unit_requires_a_fresh_exact_lift() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let key = machine_key_for_test(0x1000);
        let ir = machine_ir(key);
        let _owner = &ir;
        let bytes = [0x40, 0xeb, 0xfd];
        let entry = machine_publication(&cache, key, &bytes);
        let slot = Arc::new(AtomicU64::new(0));
        lifetime.register_slot(&slot);
        // SAFETY: a live registered slot.
        assert!(unsafe { cache.publish_link_if_current(lifetime.epoch(), entry, at(&slot)) });
        let mut participant = lifetime.participant();
        let guard = participant.enter();
        let before = cache.proof_generation();
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        assert_eq!(slot.load(Ordering::SeqCst), 0);
        assert!(!guard.admits(entry));
        assert!(cache.registered_machine_unit(&key).is_none());
        assert!(
            lifetime.retired_units().is_empty(),
            "suspect allocation is retained"
        );
        drop(guard);
        // Old lift bytes are not registered after a store, even if equal.
        let _image_ir = cache.machine_lift_image(key, before, bytes.to_vec());
        let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), bytes.to_vec());
        assert_eq!(
            cache
                .revalidate_machine_unit(
                    &key,
                    cache.proof_generation(),
                    &ir,
                    _image_ir.as_ref(),
                    |_| {}
                )
                .unwrap()
                .generation(),
            entry.generation()
        );
        assert!(participant.enter().admits(entry));
        assert_eq!(
            slot.load(Ordering::SeqCst),
            0,
            "reactivation never restores old edges"
        );
        // A different opcode with identical extent/key must retire the old unit.
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        let _image_ir =
            cache.machine_lift_image(key, cache.proof_generation(), vec![0x48, 0xeb, 0xfd]);
        assert!(cache
            .revalidate_machine_unit(
                &key,
                cache.proof_generation(),
                &ir,
                _image_ir.as_ref(),
                |_| {}
            )
            .is_none());
        assert_eq!(lifetime.retired_units().len(), 1);
        assert!(machine_images(&cache).0.is_empty());
    }

    #[test]
    fn suspect_machine_units_are_bounded_and_flushed_with_ownership() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        #[cfg(feature = "test-hooks")]
        crate::churn::set_on(true);
        #[cfg(feature = "test-hooks")]
        let mut pressure = (0u64, 0u32);
        for index in 0..MACHINE_SUSPECT_CAP as u64 + 44 {
            let key = machine_key_for_test(0x1000 + index * 16);
            machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
            cache.invalidate_written_recorded(key.physical_pc, key.physical_pc + 1, |_| {});
            #[cfg(feature = "test-hooks")]
            {
                let mut events = Vec::new();
                crate::churn::take(&mut events);
                for event in events {
                    match event {
                        crate::churn::Event::Diagnostic("suspect-pressure", "cap-evicted") => {
                            pressure.0 += 1
                        }
                        crate::churn::Event::SuspectPressure(count, cap) => {
                            pressure.1 = pressure.1.max(count);
                            assert_eq!(cap as usize, MACHINE_SUSPECT_CAP);
                        }
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(
            cache
                .spans
                .read()
                .unwrap()
                .machine
                .as_ref()
                .unwrap()
                .suspect
                .units
                .len(),
            MACHINE_SUSPECT_CAP
        );
        assert_eq!(lifetime.retired_units().len(), 44);
        #[cfg(feature = "test-hooks")]
        {
            assert_eq!(pressure, (44, MACHINE_SUSPECT_CAP as u32));
            crate::churn::set_on(false);
        }
        let oldest = machine_key_for_test(0x1000);
        let newest = machine_key_for_test(0x1000 + (MACHINE_SUSPECT_CAP as u64 + 43) * 16);
        let ir = machine_ir(newest);
        let _owner = &ir;
        let _image_ir =
            cache.machine_lift_image(newest, cache.proof_generation(), vec![0x40, 0xeb, 0xfd]);
        assert!(cache
            .revalidate_machine_unit(
                &newest,
                cache.proof_generation(),
                &ir,
                _image_ir.as_ref(),
                |_| {}
            )
            .is_some());
        assert!(!cache
            .machine
            .get()
            .unwrap()
            .map
            .read()
            .unwrap()
            .contains_key(&oldest));
        cache.invalidate_overlapping(0, u64::MAX, || {});
        assert_eq!(lifetime.retired_units().len(), MACHINE_SUSPECT_CAP + 44);
        assert!(cache.machine.get().unwrap().map.read().unwrap().is_empty());
        assert!(machine_images(&cache).0.is_empty());
        let spans = cache.spans.read().unwrap();
        let machine = spans.machine.as_ref().unwrap();
        assert!(machine.suspect.units.is_empty());
        assert!(cache
            .memory_counts
            .iter()
            .take(3)
            .all(|n| n.load(Ordering::Relaxed) == 0));
    }

    #[test]
    fn a_machine_request_stored_to_is_still_cancelled() {
        let cache = TranslationCache::new();
        let key = machine_key_for_test(0x1000);
        let ir = machine_ir(key);
        let _owner = &ir;
        let _image_ir =
            cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd]);
        let id = cache
            .begin_machine_tier_up(
                key,
                cache.proof_generation(),
                vec![(0x1000, 3)],
                _image_ir.as_ref(),
                None,
                |_| {},
            )
            .unwrap();
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        assert!(!cache.publish_machine(key, compiled(), None, id, |_| {}));
        let (units, requests) = machine_images(&cache);
        assert!(requests.is_empty() && units.is_empty());
    }
    #[test]
    fn a_suspect_is_released_on_unmap_and_code_lifetime_reset() {
        for reset in [false, true] {
            let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
            let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
            let key = machine_key_for_test(0x1000);
            machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
            cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
            assert!(lifetime.retired_units().is_empty());
            if reset {
                // SAFETY: no participant executes this synthetic allocation.
                unsafe { lifetime.retire_all() };
                assert!(cache.reconcile_code_lifetime(
                    Arc::new(crate::code_lifetime::CodeLifetime::managed()),
                    |_| {}
                ));
            } else {
                cache.invalidate_overlapping(0x1000, 0x2000, || {});
            }
            assert_eq!(lifetime.retired_units().len(), 1);
            assert!(cache.machine.get().unwrap().map.read().unwrap().is_empty());
            assert!(cache
                .memory_counts
                .iter()
                .take(3)
                .all(|n| n.load(Ordering::Relaxed) == 0));
        }
    }

    #[test]
    fn repeated_stores_to_a_suspect_need_no_further_unit_invalidation() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let key = machine_key_for_test(0x1000);
        let ir = machine_ir(key);
        let _owner = &ir;
        let entry = machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        let epoch = cache.epoch();
        let invalidated = cache.invalidated_blocks();
        for _ in 0..200 {
            cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        }
        assert_eq!(cache.epoch(), epoch);
        assert_eq!(cache.invalidated_blocks(), invalidated);
        let _image_ir =
            cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd]);
        assert_eq!(
            cache
                .revalidate_machine_unit(
                    &key,
                    cache.proof_generation(),
                    &ir,
                    _image_ir.as_ref(),
                    |_| {}
                )
                .unwrap()
                .generation(),
            entry.generation()
        );
        let (units, requests) = machine_images(&cache);
        let bytes: usize = requests
            .iter()
            .chain(units.values())
            .map(|b| b.weight())
            .sum();
        let spans = cache.spans.read().unwrap();
        let machine = spans.machine.as_ref().unwrap();
        assert_eq!(machine.snapshot_bytes, bytes as u64);
    }
    #[test]
    fn simultaneous_lifts_keep_their_own_source_snapshots() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let key = machine_key_for_test(0x1000);
        let a = machine_ir(key);
        let _owner = &a;
        let b = machine_ir(key);
        let _owner = &b;
        let generation = cache.proof_generation();
        let _image_a = cache.machine_lift_image(key, generation, vec![0x40, 0xeb, 0xfd]);
        let _image_b = cache.machine_lift_image(key, generation, vec![0x48, 0xeb, 0xfd]);
        let request = cache
            .begin_machine_tier_up(
                key,
                generation,
                vec![(0x1000, 3)],
                _image_a.as_ref(),
                None,
                |_| {},
            )
            .unwrap();
        let entry = lifetime
            .register(CompiledPtr::new(0x100000 as *const u8), 64)
            .entry();
        assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, request, |_| {}));
        cache.machine_request(request);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        let c = machine_ir(key);
        let _image_c =
            cache.machine_lift_image(key, cache.proof_generation(), vec![0x48, 0xeb, 0xfd]);
        assert!(
            cache
                .revalidate_machine_unit(
                    &key,
                    cache.proof_generation(),
                    &c,
                    _image_c.as_ref(),
                    |_| {}
                )
                .is_none(),
            "unit A must not have acquired lift B's bytes"
        );
        assert_eq!(lifetime.retired_units().len(), 1);
    }

    #[test]
    fn a_reconciled_lift_keeps_its_bytes_across_disjoint_stores() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let key = machine_key_for_test(0x1000);
        let a = machine_ir(key);
        let _owner = &a;
        let bytes = vec![0x40, 0xeb, 0xfd];
        let _image_a = cache.machine_lift_image(key, cache.proof_generation(), bytes.clone());
        for _ in 0..50 {
            cache.invalidate_written_recorded(0x1800, 0x1801, |_| {});
        }
        // The owning proof retained this IR across the disjoint writes.
        _image_a
            .as_ref()
            .unwrap()
            .reconcile(cache.proof_generation());
        let request = cache
            .begin_machine_tier_up(
                key,
                cache.proof_generation(),
                vec![(0x1000, 3)],
                _image_a.as_ref(),
                None,
                |_| {},
            )
            .unwrap();
        let entry = lifetime
            .register(CompiledPtr::new(0x100000 as *const u8), 64)
            .entry();
        assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, request, |_| {}));
        cache.machine_request(request);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        let b = machine_ir(key);
        let _owner = &b;
        let _image_b = cache.machine_lift_image(key, cache.proof_generation(), bytes);
        assert_eq!(
            cache
                .revalidate_machine_unit(
                    &key,
                    cache.proof_generation(),
                    &b,
                    _image_b.as_ref(),
                    |_| {}
                )
                .unwrap()
                .generation(),
            entry.generation()
        );
        assert!(lifetime.retired_units().is_empty());
    }
    #[test]
    fn a_live_machine_lookup_requires_the_reconciled_image() {
        let cache = TranslationCache::new();
        let key = machine_key_for_test(0x1000);
        let entry = machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        let original = cache.proof_generation();
        let image = cache
            .machine_lift_image(key, original, vec![0x40, 0xeb, 0xfd])
            .unwrap();
        cache.invalidate_written_recorded(0x1800, 0x1801, |_| {});
        let generation = cache.proof_generation();
        assert!(cache.machine_unit(&key, generation, &image).is_none());
        image.reconcile(generation);
        assert_eq!(image.generation, original);
        assert_eq!(
            cache
                .machine_unit(&key, generation, &image)
                .unwrap()
                .generation(),
            entry.generation()
        );
        let mut other = key;
        other.model_semantics_id += 1;
        let other = cache
            .machine_lift_image(other, generation, vec![0x40, 0xeb, 0xfd])
            .unwrap();
        assert!(cache.machine_unit(&key, generation, &other).is_none());
    }

    #[test]
    fn a_request_cannot_claim_an_image_from_before_an_unseen_store() {
        let cache = TranslationCache::new();
        let key = machine_key_for_test(0x1000);
        let image = cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        assert!(matches!(
            cache.begin_machine_tier_up(
                key,
                cache.proof_generation(),
                vec![(0x1000, 3)],
                image.as_ref(),
                None,
                |_| {}
            ),
            Err(Unclaimed::Generation)
        ));
        assert!(cache
            .spans
            .read()
            .unwrap()
            .machine
            .as_ref()
            .unwrap()
            .pending
            .is_empty());
    }

    #[test]
    fn a_raced_revalidation_keeps_the_suspect_until_a_fresh_retry() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let key = machine_key_for_test(0x1000);
        machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        let ir = machine_ir(key);
        let _owner = &ir;
        let generation = cache.proof_generation();
        let _image_ir = cache.machine_lift_image(key, generation, vec![0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(0x1800, 0x1801, |_| {});
        assert!(cache
            .revalidate_machine_unit(&key, generation, &ir, _image_ir.as_ref(), |_| {})
            .is_none());
        assert!(lifetime.retired_units().is_empty());
        assert!(cache
            .machine
            .get()
            .unwrap()
            .map
            .read()
            .unwrap()
            .contains_key(&key));
        let fresh = cache.machine_lift_image(key, cache.proof_generation(), vec![0x48, 0xeb, 0xfd]);
        assert!(cache
            .revalidate_machine_unit(&key, cache.proof_generation(), &ir, fresh.as_ref(), |_| {})
            .is_none());
        assert_eq!(lifetime.retired_units().len(), 1);
        machine_publication(&cache, key, &[0x48, 0xeb, 0xfd]);
        assert!(cache.registered_machine_unit(&key).is_some());
    }

    #[test]
    fn a_current_lookup_cannot_reuse_a_pre_store_lift_image() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let key = machine_key_for_test(0x1000);
        machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        let ir = machine_ir(key);
        let _owner = &ir;
        let _image_ir =
            cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        // The lookup samples the new generation, but this exact IR read before
        // the store. Equality of its stale snapshot cannot license entry.
        assert!(cache
            .revalidate_machine_unit(
                &key,
                cache.proof_generation(),
                &ir,
                _image_ir.as_ref(),
                |_| {}
            )
            .is_none());
        assert!(lifetime.retired_units().is_empty());
        assert_eq!(cache.memory_stats().compiled_entries, 1);
    }

    #[test]
    fn a_busy_retry_keeps_the_original_lift_image() {
        let cache = TranslationCache::new();
        let mem = crate::Memory::new(crate::MemoryModel::Flat { size: 0x4000 });
        let key = machine_key_for_test(0x1000);
        let ir = machine_ir(key);
        let _owner = &ir;
        let bytes = vec![0x40, 0xeb, 0xfd];
        let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), bytes.clone());
        for _ in 0..3 {
            let id = cache
                .begin_machine_tier_up(
                    key,
                    cache.proof_generation(),
                    vec![(0x1000, 3)],
                    _image_ir.as_ref(),
                    None,
                    |_| {},
                )
                .unwrap();
            cache.machine_request(id);
            cache.abandon_machine_tier_up(key, &mem);
        }
        let id = cache
            .begin_machine_tier_up(
                key,
                cache.proof_generation(),
                vec![(0x1000, 3)],
                _image_ir.as_ref(),
                None,
                |_| {},
            )
            .unwrap();
        let entry = cache
            .code_lifetime()
            .register(CompiledPtr::new(0x100000 as *const u8), 64)
            .entry();
        assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
        assert_eq!(&**machine_images(&cache).0[&key], bytes);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        assert!(cache
            .spans
            .read()
            .unwrap()
            .machine
            .as_ref()
            .unwrap()
            .suspect
            .units
            .contains_key(&key));
    }

    #[test]
    fn publication_can_replace_a_suspect_missed_by_lookup() {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let key = machine_key_for_test(0x1000);
        machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        let ir = machine_ir(key);
        let _owner = &ir;
        let _image_ir =
            cache.machine_lift_image(key, cache.proof_generation(), vec![0x48, 0xeb, 0xfd]);
        let id = cache
            .begin_machine_tier_up(
                key,
                cache.proof_generation(),
                vec![(0x1000, 3)],
                _image_ir.as_ref(),
                None,
                |_| {},
            )
            .unwrap();
        let entry = lifetime
            .register(CompiledPtr::new(0x200000 as *const u8), 64)
            .entry();
        assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
        assert_eq!(
            cache.registered_machine_unit(&key).unwrap().generation(),
            entry.generation()
        );
        assert_eq!(lifetime.retired_units().len(), 1);
    }
    #[cfg(feature = "test-hooks")]
    #[test]
    fn churn_diagnostics_distinguish_missing_images_and_comparisons() {
        crate::churn::set_on(true);
        let mut events = Vec::new();
        crate::churn::take(&mut events);
        events.clear();
        let cache = TranslationCache::with_code_lifetime(Some(Arc::new(
            crate::code_lifetime::CodeLifetime::managed(),
        )));
        let key = machine_key_for_test(0x1000);
        let ir = machine_ir(key);
        let _owner = &ir;
        let mut captured_key = key;
        captured_key.model_semantics_id ^= 1;
        let _image_ir = cache.machine_lift_image(
            captured_key,
            cache.proof_generation(),
            vec![0x40, 0xeb, 0xfd],
        );
        let id = cache
            .begin_machine_tier_up(
                key,
                cache.proof_generation(),
                vec![(0x1000, 3)],
                _image_ir.as_ref(),
                None,
                |_| {},
            )
            .unwrap();
        let entry = cache
            .code_lifetime()
            .register(CompiledPtr::new(0x100000 as *const u8), 64)
            .entry();
        assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
        cache.machine_request(id);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        assert!(cache.registered_machine_unit(&key).is_none());
        machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        let _image_ir =
            cache.machine_lift_image(key, cache.proof_generation(), vec![0x48, 0xeb, 0xfd]);
        assert!(cache
            .revalidate_machine_unit(
                &key,
                cache.proof_generation(),
                &ir,
                _image_ir.as_ref(),
                |_| {}
            )
            .is_none());
        crate::churn::take(&mut events);
        crate::churn::set_on(false);
        let mut census = crate::churn::ChurnCensus::default();
        census.ingest(&mut events, 0, |_, _| false);
        for (name, count) in [
            ("image/request/extent-key-mismatch", 1),
            ("image/key/model", 1),
            ("suspect-rejected/no-image", 1),
            ("suspect/no-image/extent-key-mismatch", 1),
            ("image/request/attached", 1),
            ("reactivate/bytes-differ", 1),
        ] {
            assert_eq!(census.diagnostics.get(name), Some(&count), "{name}");
        }
        assert_eq!(census.first_differing_offsets.get(&0), Some(&1));
        assert!(census
            .report(0, 0)
            .contains("diagnostic suspect-rejected/suspend-refused: 0"));
    }
}
