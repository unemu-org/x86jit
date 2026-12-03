//! Process-global host-PC → guest-RIP side table for guard-page fault recovery.
//! Writers publish immutable AVL roots (§8.2; decision-13). Only writers own
//! reference counts. A reader selects one of two counters, increments it and
//! validates the selection before loading a root. After one failed validation it
//! also enters the other counter, then loads a root without retrying validation.
//! Writers publish a new root, switch new readers to the other counter and
//! retain obsolete roots until the previous counter drains. Later publications
//! remain pending until that batch drains, so only one switch can be outstanding.
//! Validated new readers cannot
//! extend an old batch's grace period; fallback readers briefly pin both counters.
//! Index, counter and root operations are all SeqCst;
//! see design/code-memory-provider.md, Phase 3 lifetime protocol, for the proof.
//!
//! A signal interrupting publication can finish on either root, even when the
//! interrupted thread holds the writer mutex or is freeing an older tree. Readers
//! never lock, allocate, free, touch reference counts, or wait for a writer. Nested
//! handlers are counted independently. Only writer/cold maintenance paths reclaim.
//! Reader entry performs at most one validation and two counter increments.
//! Atomic RMWs may retry on LL/SC hosts, so signal safety does not imply bounded
//! wall-clock reader-entry latency.
//! Returned values own their data; no reference escapes a reader critical section.
//! Normal signal return/unwinding must run the guard's destructor; abandoning a
//! handler with a nonlocal jump would pin the grace period (and is unsupported).
//!
//! Live storage is O(n); unreclaimed paths depend on writes during a reader grace
//! period. Invalidation does not remove ranges: executable code is still retained.
//! Removal is reserved for callers that have established execution quiescence.

use crate::jit_abi::fault::FrameRecipe;
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Default)]
struct Accounting {
    nodes: AtomicU64,
    entries: AtomicU64,
    sources: AtomicU64,
    traps: AtomicU64,
    instructions: AtomicU64,
}

/// Retained allocation sizes, excluding allocator bookkeeping. Shared payloads
/// are charged once, including payloads still held by deferred roots.
#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryStats {
    pub nodes: u64,
    pub entries: u64,
    pub sources: u64,
    pub traps: u64,
    pub recipes: u64,
    pub instructions: u64,
    pub writer_storage: u64,
}
impl MemoryStats {
    pub fn total(self) -> u64 {
        self.nodes
            + self.entries
            + self.sources
            + self.traps
            + self.recipes
            + self.instructions
            + self.writer_storage
    }
}

const ARC_HEADER: usize = 2 * std::mem::size_of::<usize>();
const fn arc_bytes<T>() -> usize {
    let alignment = if std::mem::align_of::<T>() > std::mem::align_of::<usize>() {
        std::mem::align_of::<T>()
    } else {
        std::mem::align_of::<usize>()
    };
    (std::mem::size_of::<T>() + ARC_HEADER + alignment - 1) & !(alignment - 1)
}

const MAX_ENTRIES: usize = 1024 * 4096;
const MAX_TRAP_SITES: usize = 64 * 1024 * 1024;

/// Direction of a faulting transfer in compiled guest code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestAccessKind {
    Read,
    Write,
    ReadWrite,
}

/// One potentially faulting host instruction accessing guest memory.
/// Split operands have a record for each host transfer, with that transfer's width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestTrapSite {
    pub host_offset: u32,
    /// RIP of the access owner, independent of a merged consumer's source location.
    pub guest_rip: u64,
    pub access: GuestAccessKind,
    /// Transfer width in bytes.
    pub width: u8,
}

/// The code map cannot accept a registration: its function or trap-site capacity
/// is exhausted, or process-global registration is disabled by the shared-child
/// marker. The existing error type covers both cases for API compatibility;
/// [`check_jit_allowed`] distinguishes process admission refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeMapFull;

/// Identity of the compiled unit published with its immutable code-map entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum FaultUnit {
    Block,
    Region { entry_rip: u64 },
}

// Fixed-width little-endian columns preserve binary search while choosing the
// smallest width needed by each unit. RIP deltas wrap so arbitrary full-width
// instruction identities (including around u64::MAX) remain lossless.
struct Metadata {
    bytes: Box<[u8]>,
    rips: u32,
    sources: u32,
    traps: u32,
    host_width: u8,
    index_width: u8,
    rip_width: u8,
    base_rip: u64,
}
impl Metadata {
    fn width(n: u64) -> u8 {
        ((64 - n.leading_zeros()).max(1).div_ceil(8)) as u8
    }
    fn push(bytes: &mut Vec<u8>, n: u64, width: u8) {
        bytes.extend_from_slice(&n.to_le_bytes()[..width as usize]);
    }
    fn get(&self, offset: usize, width: u8) -> u64 {
        let mut n = [0; 8];
        n[..width as usize].copy_from_slice(&self.bytes[offset..offset + width as usize]);
        u64::from_le_bytes(n)
    }
    fn new(table: &[(u32, u32)], rips: &[u64], traps: &[GuestTrapSite]) -> Self {
        let mut all_rips = rips.to_vec();
        let mut indexes: std::collections::HashMap<u64, u32> = rips
            .iter()
            .enumerate()
            .map(|(i, &rip)| (rip, i as u32))
            .collect();
        let trap_indexes: Vec<_> = traps
            .iter()
            .map(|s| {
                *indexes.entry(s.guest_rip).or_insert_with(|| {
                    let i = u32::try_from(all_rips.len()).expect("CodeMap RIP table too large");
                    all_rips.push(s.guest_rip);
                    i
                })
            })
            .collect();
        let base_rip = all_rips.first().copied().unwrap_or(0);
        let rip_width = Self::width(
            all_rips
                .iter()
                .map(|r| r.wrapping_sub(base_rip))
                .max()
                .unwrap_or(0),
        );
        let host_width = Self::width(
            table
                .iter()
                .map(|t| t.0)
                .chain(traps.iter().map(|s| s.host_offset))
                .max()
                .unwrap_or(0) as u64,
        );
        let index_width = Self::width(all_rips.len().saturating_sub(1) as u64);
        let mut bytes = Vec::new();
        for rip in &all_rips {
            Self::push(&mut bytes, rip.wrapping_sub(base_rip), rip_width);
        }
        for &(offset, index) in table {
            Self::push(&mut bytes, offset as u64, host_width);
            Self::push(&mut bytes, index as u64, index_width);
        }
        for (s, index) in traps.iter().zip(trap_indexes) {
            Self::push(&mut bytes, s.host_offset as u64, host_width);
            Self::push(&mut bytes, index as u64, index_width);
            bytes.push(s.access as u8);
            bytes.push(s.width);
        }
        Self {
            bytes: bytes.into_boxed_slice(),
            rips: u32::try_from(all_rips.len()).unwrap(),
            sources: u32::try_from(table.len()).unwrap(),
            traps: u32::try_from(traps.len()).unwrap(),
            host_width,
            index_width,
            rip_width,
            base_rip,
        }
    }
    fn source_bytes(&self) -> usize {
        self.rips as usize * self.rip_width as usize
            + self.sources as usize * (self.host_width + self.index_width) as usize
    }
    fn rip(&self, offset: usize) -> u64 {
        let index = self.get(offset, self.index_width) as usize;
        self.base_rip
            .wrapping_add(self.get(index * self.rip_width as usize, self.rip_width))
    }
    fn source(&self, off: u32) -> Option<u64> {
        let base = self.rips as usize * self.rip_width as usize;
        let stride = (self.host_width + self.index_width) as usize;
        let mut lo = 0;
        let mut hi = self.sources as usize;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.get(base + mid * stride, self.host_width) <= off as u64 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        (lo > 0).then(|| self.rip(base + (lo - 1) * stride + self.host_width as usize))
    }
    fn trap(&self, off: u32) -> Option<GuestTrapSite> {
        let base = self.source_bytes();
        let stride = (self.host_width + self.index_width + 2) as usize;
        let mut lo = 0;
        let mut hi = self.traps as usize;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let at = base + mid * stride;
            match self.get(at, self.host_width).cmp(&(off as u64)) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    let tail = at + (self.host_width + self.index_width) as usize;
                    return Some(GuestTrapSite {
                        host_offset: off,
                        guest_rip: self.rip(at + self.host_width as usize),
                        access: match self.bytes[tail] {
                            0 => GuestAccessKind::Read,
                            1 => GuestAccessKind::Write,
                            _ => GuestAccessKind::ReadWrite,
                        },
                        width: self.bytes[tail + 1],
                    });
                }
            }
        }
        None
    }
}

struct Instruction {
    info: crate::fault::InstructionFaultInfo,
    accounting: Arc<Accounting>,
}
impl Instruction {
    fn bytes(&self) -> usize {
        arc_bytes::<Self>() + self.info.retained_address_bytes()
    }
    fn new(info: crate::fault::InstructionFaultInfo, accounting: Arc<Accounting>) -> Arc<Self> {
        let value = Self { info, accounting };
        value
            .accounting
            .instructions
            .fetch_add(value.bytes() as u64, Ordering::Relaxed);
        Arc::new(value)
    }
}
impl Drop for Instruction {
    fn drop(&mut self) {
        self.accounting
            .instructions
            .fetch_sub(self.bytes() as u64, Ordering::Relaxed);
    }
}
struct UnitInstruction {
    rip: u64,
    shared: Arc<Instruction>,
}

struct Entry {
    start: usize,
    end: usize,
    metadata: Metadata,
    recipe: Option<Arc<FrameRecipe>>,
    instructions: Box<[UnitInstruction]>,
    unit: Option<FaultUnit>,
    accounting: Arc<Accounting>,
}
impl Entry {
    fn account(&self, add: bool) {
        let a = &self.accounting;
        let sources = self.metadata.source_bytes();
        for (counter, bytes) in [
            (&a.entries, arc_bytes::<Self>()),
            (&a.sources, sources),
            (&a.traps, self.metadata.bytes.len() - sources),
            (&a.instructions, std::mem::size_of_val(&*self.instructions)),
        ] {
            if add {
                counter.fetch_add(bytes as u64, Ordering::Relaxed);
            } else {
                counter.fetch_sub(bytes as u64, Ordering::Relaxed);
            }
        }
    }
}
impl Drop for Entry {
    fn drop(&mut self) {
        self.account(false);
    }
}

struct Counts {
    entries: usize,
    traps: usize,
    root: Option<Arc<Node>>,
    retired: Vec<Arc<Node>>,
    draining: Vec<Arc<Node>>,
    draining_epoch: Option<usize>,
    publication: u64,
    draining_through: u64,
    completed_through: u64,
    recipes: Vec<Arc<FrameRecipe>>,
    instructions: Vec<Arc<Instruction>>,
}

struct Node {
    entry: Arc<Entry>,
    left: Option<Arc<Node>>,
    right: Option<Arc<Node>>,
    height: u8,
}
impl Drop for Node {
    fn drop(&mut self) {
        self.entry
            .accounting
            .nodes
            .fetch_sub(arc_bytes::<Self>() as u64, Ordering::Relaxed);
    }
}
impl Node {
    fn height(node: &Option<Arc<Self>>) -> u8 {
        node.as_ref().map_or(0, |n| n.height)
    }
    fn new(entry: Arc<Entry>, left: Option<Arc<Self>>, right: Option<Arc<Self>>) -> Arc<Self> {
        entry
            .accounting
            .nodes
            .fetch_add(arc_bytes::<Self>() as u64, Ordering::Relaxed);
        let height = 1 + Self::height(&left).max(Self::height(&right));
        Arc::new(Self {
            entry,
            left,
            right,
            height,
        })
    }
    fn balanced(entry: Arc<Entry>, left: Option<Arc<Self>>, right: Option<Arc<Self>>) -> Arc<Self> {
        if Self::height(&left) > Self::height(&right) + 1 {
            let l = left.as_ref().unwrap();
            if Self::height(&l.left) >= Self::height(&l.right) {
                return Self::new(
                    l.entry.clone(),
                    l.left.clone(),
                    Some(Self::new(entry, l.right.clone(), right)),
                );
            }
            let p = l.right.as_ref().unwrap();
            return Self::new(
                p.entry.clone(),
                Some(Self::new(l.entry.clone(), l.left.clone(), p.left.clone())),
                Some(Self::new(entry, p.right.clone(), right)),
            );
        }
        if Self::height(&right) > Self::height(&left) + 1 {
            let r = right.as_ref().unwrap();
            if Self::height(&r.right) >= Self::height(&r.left) {
                return Self::new(
                    r.entry.clone(),
                    Some(Self::new(entry, left, r.left.clone())),
                    r.right.clone(),
                );
            }
            let p = r.left.as_ref().unwrap();
            return Self::new(
                p.entry.clone(),
                Some(Self::new(entry, left, p.left.clone())),
                Some(Self::new(r.entry.clone(), p.right.clone(), r.right.clone())),
            );
        }
        Self::new(entry, left, right)
    }
    fn insert(node: &Option<Arc<Self>>, entry: Arc<Entry>) -> Arc<Self> {
        let Some(n) = node else {
            return Self::new(entry, None, None);
        };
        if entry.end <= n.entry.start {
            Self::balanced(
                n.entry.clone(),
                Some(Self::insert(&n.left, entry)),
                n.right.clone(),
            )
        } else {
            assert!(entry.start >= n.entry.end, "CodeMap host ranges overlap");
            Self::balanced(
                n.entry.clone(),
                n.left.clone(),
                Some(Self::insert(&n.right, entry)),
            )
        }
    }
    fn remove(node: &Arc<Self>, start: usize) -> Option<Arc<Self>> {
        if start < node.entry.start {
            return Some(Self::balanced(
                node.entry.clone(),
                Self::remove(node.left.as_ref().unwrap(), start),
                node.right.clone(),
            ));
        }
        if start > node.entry.start {
            return Some(Self::balanced(
                node.entry.clone(),
                node.left.clone(),
                Self::remove(node.right.as_ref().unwrap(), start),
            ));
        }
        match (&node.left, &node.right) {
            (None, right) => right.clone(),
            (left, None) => left.clone(),
            (left, Some(right)) => {
                let mut successor = right;
                while let Some(l) = &successor.left {
                    successor = l;
                }
                Some(Self::balanced(
                    successor.entry.clone(),
                    left.clone(),
                    Self::remove(right, successor.entry.start),
                ))
            }
        }
    }
}

struct ReadGuard<'a> {
    map: &'a CodeMap,
    epoch: usize,
    both: bool,
    root: *const Node,
}
impl ReadGuard<'_> {
    fn root(&self) -> Option<&Node> {
        #[cfg(test)]
        assert!(
            !CHILD_TEST_POISON.with(std::cell::Cell::get),
            "child consulted parent code map"
        );
        // SAFETY: this reference cannot outlive the guard. The current root
        // and every root retired since reader entry still have writer owners.
        unsafe { self.root.as_ref() }
    }

    fn find_entry(&self, pc: usize, visit: &mut impl FnMut()) -> Option<&Entry> {
        let mut node = self.root();
        while let Some(n) = node {
            visit();
            let e = &*n.entry;
            if pc < e.start {
                node = n.left.as_deref();
            } else if pc >= e.end {
                node = n.right.as_deref();
            } else {
                return Some(e);
            }
        }
        None
    }
}
impl Drop for ReadGuard<'_> {
    fn drop(&mut self) {
        self.map.readers[self.epoch].fetch_sub(1, Ordering::SeqCst);
        if self.both {
            self.map.readers[self.epoch ^ 1].fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Host-PC → guest-RIP map (see module docs for signal safety).
pub struct CodeMap {
    root: AtomicPtr<Node>,
    reader_epoch: AtomicUsize,
    readers: [AtomicUsize; 2],
    accounting: OnceLock<Arc<Accounting>>,
    /// Only writers read or update the count; readers never take this mutex.
    len: Mutex<Counts>,
    capacity: usize,
    trap_capacity: usize,
}

/// Completion of one range removal's signal-reader grace period. This token
/// borrows its map and cannot be applied to another map or a later generation
/// at the same address. It does not establish execution grace or authorize
/// release of compiler/module records or executable storage.
#[must_use = "poll signal-reader completion before releasing removed metadata or code"]
pub struct RangeRemoval<'a> {
    map: &'a CodeMap,
    owner: ProcessIdentity,
    publication: u64,
}

impl RangeRemoval<'_> {
    /// Cold maintenance under the writer mutex: poll the specific removal batch
    /// without waiting for readers and prune unreferenced shared metadata. New
    /// publications cannot postpone a completed token. An inherited token returns
    /// false before touching a parent mutex.
    pub fn is_complete(&self) -> bool {
        if self.owner != ProcessIdentity::current() {
            return false;
        }
        let mut len = self.map.len.lock().unwrap();
        self.map.reclaim(&mut len);
        CodeMap::prune_pools(&mut len);
        len.completed_through >= self.publication
    }
}

impl CodeMap {
    const fn new() -> Self {
        Self::with_capacity(MAX_ENTRIES)
    }

    const fn with_capacity(capacity: usize) -> Self {
        Self {
            root: AtomicPtr::new(ptr::null_mut()),
            reader_epoch: AtomicUsize::new(0),
            readers: [AtomicUsize::new(0), AtomicUsize::new(0)],
            accounting: OnceLock::new(),
            len: Mutex::new(Counts {
                entries: 0,
                traps: 0,
                root: None,
                retired: Vec::new(),
                draining: Vec::new(),
                draining_epoch: None,
                publication: 0,
                draining_through: 0,
                completed_through: 0,
                recipes: Vec::new(),
                instructions: Vec::new(),
            }),
            capacity,
            trap_capacity: MAX_TRAP_SITES,
        }
    }

    /// Register a function. Host ranges must not overlap; `table` must be sorted
    /// ascending by host offset, with each index indexing `guest_rips`.
    /// Cold path: locks and allocates. Capacity exhaustion leaves the map unchanged.
    pub fn register(
        &self,
        start: usize,
        code_len: u32,
        table: Box<[(u32, u32)]>,
        guest_rips: Box<[u64]>,
    ) -> Result<(), CodeMapFull> {
        self.register_with_traps(start, code_len, table, guest_rips, Vec::new())
    }

    /// Register source locations and sorted, unique guest trap sites together.
    /// Spare trap capacity is discarded; tables use dense per-unit widths.
    /// Either capacity limit leaves the map intact.
    pub fn register_with_traps(
        &self,
        start: usize,
        code_len: u32,
        table: Box<[(u32, u32)]>,
        guest_rips: Box<[u64]>,
        traps: Vec<GuestTrapSite>,
    ) -> Result<(), CodeMapFull> {
        self.register_with_recovery(start, code_len, table, guest_rips, traps, None)
    }

    /// Publish a function's unwind recipe and exact transfer records atomically.
    #[allow(clippy::too_many_arguments)]
    pub fn register_with_recovery(
        &self,
        start: usize,
        code_len: u32,
        table: Box<[(u32, u32)]>,
        guest_rips: Box<[u64]>,
        traps: Vec<GuestTrapSite>,
        recipe: Option<FrameRecipe>,
    ) -> Result<(), CodeMapFull> {
        self.register_with_fault_info(
            start,
            code_len,
            table,
            guest_rips,
            traps,
            recipe,
            Vec::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn register_with_fault_info(
        &self,
        start: usize,
        code_len: u32,
        table: Box<[(u32, u32)]>,
        guest_rips: Box<[u64]>,
        traps: Vec<GuestTrapSite>,
        recipe: Option<FrameRecipe>,
        instructions: Vec<crate::fault::InstructionFaultInfo>,
    ) -> Result<(), CodeMapFull> {
        self.register_with_fault_path(
            start,
            code_len,
            table,
            guest_rips,
            traps,
            recipe,
            instructions,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn register_with_fault_path(
        &self,
        start: usize,
        code_len: u32,
        table: Box<[(u32, u32)]>,
        guest_rips: Box<[u64]>,
        traps: Vec<GuestTrapSite>,
        recipe: Option<FrameRecipe>,
        instructions: Vec<crate::fault::InstructionFaultInfo>,
        unit: Option<FaultUnit>,
    ) -> Result<(), CodeMapFull> {
        assert!(
            table.iter().all(|&(_, i)| (i as usize) < guest_rips.len()),
            "CodeMap RIP index out of bounds"
        );
        assert!(traps
            .windows(2)
            .all(|s| s[0].host_offset < s[1].host_offset));
        assert!(traps.iter().all(|s| s.host_offset < code_len));
        // The compact per-unit tables store counts as u32: reject larger inputs here,
        // before the writer lock, so a bad registration cannot poison the map.
        assert!(
            u32::try_from(guest_rips.len()).is_ok()
                && u32::try_from(table.len()).is_ok()
                && u32::try_from(traps.len()).is_ok(),
            "CodeMap per-unit table count exceeds u32"
        );
        let end = start
            .checked_add(code_len as usize)
            .expect("CodeMap host range overflow");
        let retained_traps = traps.len();
        let mut len = self.len.lock().unwrap();
        if len.entries >= self.capacity || retained_traps > self.trap_capacity - len.traps {
            return Err(CodeMapFull);
        }
        let accounting = self
            .accounting
            .get_or_init(|| Arc::new(Accounting::default()))
            .clone();
        let recipe =
            recipe.map(
                |r| match len.recipes.binary_search_by(|prior| (**prior).cmp(&r)) {
                    Ok(i) => len.recipes[i].clone(),
                    Err(i) => {
                        let recipe = Arc::new(r);
                        len.recipes.insert(i, recipe.clone());
                        recipe
                    }
                },
            );
        let instructions = instructions
            .into_iter()
            .map(|info| {
                let rip = info.rip;
                let shared = if let Some(key) = info.shared_key() {
                    match len
                        .instructions
                        .binary_search_by_key(&key, |prior| prior.info.shared_key().unwrap())
                    {
                        Ok(i) => len.instructions[i].clone(),
                        Err(i) => {
                            let shared = Instruction::new(info, accounting.clone());
                            len.instructions.insert(i, shared.clone());
                            shared
                        }
                    }
                } else {
                    Instruction::new(info, accounting.clone())
                };
                UnitInstruction { rip, shared }
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let entry = Arc::new(Entry {
            start,
            end,
            unit,
            metadata: Metadata::new(&table, &guest_rips, &traps),
            recipe,
            instructions,
            accounting,
        });
        entry.account(true);
        let root = Some(Node::insert(&len.root, entry));
        self.publish(&mut len, root);
        len.entries += 1;
        len.traps += retained_traps;
        Ok(())
    }

    fn read(&self) -> ReadGuard<'_> {
        self.read_probed(|_| {})
    }

    fn read_probed(&self, mut probe: impl FnMut(usize)) -> ReadGuard<'_> {
        let epoch = self.reader_epoch.load(Ordering::SeqCst);
        probe(0);
        self.readers[epoch].fetch_add(1, Ordering::SeqCst);
        probe(1);
        let both = self.reader_epoch.load(Ordering::SeqCst) != epoch;
        if both {
            // Retain the first announcement while acquiring the other. Once
            // both are held no subsequent retirement batch can drain, regardless
            // of how many switches preceded the second increment. Load no root
            // until then: repeated validation could starve under publication.
            probe(3);
            self.readers[epoch ^ 1].fetch_add(1, Ordering::SeqCst);
            probe(4);
        }
        probe(2);
        ReadGuard {
            map: self,
            epoch,
            both,
            root: self.root.load(Ordering::SeqCst),
        }
    }

    fn publish(&self, len: &mut Counts, root: Option<Arc<Node>>) {
        self.publish_probed(len, root, || {});
    }

    fn publish_probed(&self, len: &mut Counts, root: Option<Arc<Node>>, mut probe: impl FnMut()) {
        len.publication = len
            .publication
            .checked_add(1)
            .expect("code-map publication versions exhausted");
        let raw = root
            .as_ref()
            .map_or(ptr::null_mut(), |n| Arc::as_ptr(n).cast_mut());
        // Keep ownership of both roots across publication, even if interrupted.
        probe();
        self.root.store(raw, Ordering::SeqCst);
        probe();
        if let Some(old) = std::mem::replace(&mut len.root, root) {
            len.retired.push(old);
        }
        probe();
        self.reclaim(len);
        probe();
    }

    fn reclaim(&self, len: &mut Counts) {
        self.reclaim_probed(len, || {});
    }

    fn reclaim_probed(&self, len: &mut Counts, mut probe: impl FnMut()) {
        // A pending root may have been seen by readers in either counter. Drain
        // the previous batch before switching again, so those older readers
        // cannot outlive a second batch that only checks the other counter.
        if let Some(epoch) = len.draining_epoch {
            if self.readers[epoch].load(Ordering::SeqCst) != 0 {
                return;
            }
            len.draining.clear();
            len.draining.shrink_to(4);
            len.completed_through = len.draining_through;
            len.draining_epoch = None;
        }
        if !len.retired.is_empty() {
            std::mem::swap(&mut len.retired, &mut len.draining);
            len.draining_through = len.publication;
            let epoch = self.reader_epoch.load(Ordering::SeqCst);
            len.draining_epoch = Some(epoch);
            probe();
            self.reader_epoch.store(epoch ^ 1, Ordering::SeqCst);
            probe();
            if self.readers[epoch].load(Ordering::SeqCst) == 0 {
                len.draining.clear();
                len.draining.shrink_to(4);
                len.completed_through = len.draining_through;
                len.draining_epoch = None;
            }
            probe();
        }
    }

    /// Remove exactly one unit range. The caller must first prevent new execution
    /// and wait for existing executions (including their cold fault paths) to end.
    /// Removed metadata stays deferred until a subsequent write or memory_stats
    /// observes completion of its signal-reader batch. A true result only means
    /// range removal, not grace completion or permission to reuse code storage.
    /// This does not establish execution quiescence and is deliberately unused by
    /// invalidation. Returns false for a missing range or a length mismatch.
    pub fn unregister(&self, start: usize, code_len: u32) -> bool {
        self.unregister_with_completion(start, code_len).is_some()
    }

    /// Remove exactly one range under the execution-quiescence prerequisites of
    /// [`Self::unregister`], returning a token for its signal-reader grace period.
    /// A missing range or length mismatch returns None. Keep the allocation
    /// generation separately: this token describes only the removed map version.
    pub fn unregister_with_completion(
        &self,
        start: usize,
        code_len: u32,
    ) -> Option<RangeRemoval<'_>> {
        let end = start.checked_add(code_len as usize)?;
        let mut len = self.len.lock().unwrap();
        let guard = self.read();
        let entry = guard.find_entry(start, &mut || {})?;
        if entry.start != start || entry.end != end {
            return None;
        }
        let traps = entry.metadata.traps as usize;
        drop(guard);
        let root = Node::remove(len.root.as_ref().unwrap(), start);
        self.publish(&mut len, root);
        len.entries -= 1;
        len.traps -= traps;
        Self::prune_pools(&mut len);
        Some(RangeRemoval {
            map: self,
            owner: ProcessIdentity::current(),
            publication: len.publication,
        })
    }

    fn prune_pools(len: &mut Counts) {
        len.recipes.retain(|r| Arc::strong_count(r) > 1);
        len.instructions.retain(|i| Arc::strong_count(i) > 1);
        len.recipes.shrink_to_fit();
        len.instructions.shrink_to_fit();
    }

    /// Reclaim obsolete versions after a signal-reader grace period and sample
    /// retained bytes. This cold operation takes the writer mutex.
    pub fn memory_stats(&self) -> MemoryStats {
        let mut len = self.len.lock().unwrap();
        self.reclaim(&mut len);
        Self::prune_pools(&mut len);
        let Some(a) = self.accounting.get() else {
            return MemoryStats::default();
        };
        MemoryStats {
            nodes: a.nodes.load(Ordering::Relaxed),
            entries: a.entries.load(Ordering::Relaxed),
            sources: a.sources.load(Ordering::Relaxed),
            traps: a.traps.load(Ordering::Relaxed),
            recipes: (len.recipes.len() * arc_bytes::<FrameRecipe>()) as u64,
            instructions: a.instructions.load(Ordering::Relaxed),
            writer_storage: ((len.retired.capacity()
                + len.draining.capacity()
                + len.recipes.capacity()
                + len.instructions.capacity())
                * std::mem::size_of::<Arc<Node>>()
                + arc_bytes::<Accounting>()) as u64,
        }
    }

    /// Resolve a host PC. Allocation-free, lock-free and async-signal-safe.
    pub fn lookup(&self, pc: usize) -> Option<u64> {
        self.lookup_probed(pc, || {})
    }

    fn lookup_probed(&self, pc: usize, mut visit: impl FnMut()) -> Option<u64> {
        let guard = self.read();
        let e = guard.find_entry(pc, &mut visit)?;
        let off = (pc - e.start) as u32;
        e.metadata.source(off)
    }

    /// Resolve an exact transfer. Lock-free and allocation-free, including when
    /// this interrupts a writer on the same thread.
    pub fn lookup_trap(&self, pc: usize) -> Option<GuestTrapSite> {
        let guard = self.read();
        Self::trap_in_entry(guard.find_entry(pc, &mut || {})?, pc)
    }

    fn trap_in_entry(e: &Entry, pc: usize) -> Option<GuestTrapSite> {
        let off = (pc - e.start) as u32;
        e.metadata.trap(off)
    }

    fn lookup_recovery(&self, pc: usize) -> Option<(GuestTrapSite, FrameRecipe)> {
        let guard = self.read();
        let entry = guard.find_entry(pc, &mut || {})?;
        let recipe = **entry.recipe.as_ref()?;
        if pc - entry.start < recipe.prologue_end as usize {
            return None;
        }
        Some((Self::trap_in_entry(entry, pc)?, recipe))
    }
}

#[cfg(test)]
std::thread_local! { static CHILD_TEST_POISON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
#[cfg(test)]
pub(crate) fn with_child_test_poison<T>(f: impl FnOnce() -> T) -> T {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            CHILD_TEST_POISON.with(|v| v.set(false));
        }
    }
    CHILD_TEST_POISON.with(|v| v.set(true));
    let _reset = Reset;
    f()
}

/// JIT use was refused in a marked shared-address-space child.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedAddressSpaceChild;

impl std::fmt::Display for SharedAddressSpaceChild {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("JIT is unavailable in a shared-address-space child")
    }
}
impl std::error::Error for SharedAddressSpaceChild {}

/// No slot remains for another shared-address-space child PID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedChildTableFull;

impl std::fmt::Display for SharedChildTableFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("shared-address-space child PID table is full")
    }
}
impl std::error::Error for SharedChildTableFull {}

const SHARED_CHILD_SLOTS: usize = 1024;
static SHARED_CHILDREN: [SharedChildSlot; SHARED_CHILD_SLOTS] =
    [const { SharedChildSlot::new() }; SHARED_CHILD_SLOTS];
static FORK_GENERATION: AtomicU64 = AtomicU64::new(0);

/// Outcome of retiring a shared-address-space child's marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedChildRetirement {
    Retired,
    NotFound,
}

struct SharedChildSlot {
    // Low 32 bits: PID (zero means vacant). High 32 bits: slot incarnation.
    // Never wrap: a spent counter stays vacant.
    version: AtomicU64,
    fork_generation: AtomicU64,
}

#[derive(Clone, Copy)]
struct SharedChildSnapshot {
    version: u64,
    identity: ProcessIdentity,
}

impl SharedChildSlot {
    const fn new() -> Self {
        Self {
            version: AtomicU64::new(0),
            fork_generation: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> Option<SharedChildSnapshot> {
        self.snapshot_probed(|| {})
    }

    fn snapshot_probed(&self, probe: impl FnOnce()) -> Option<SharedChildSnapshot> {
        // SeqCst orders the generation read between the version reads. Retirement
        // changes the version before reuse, so a reader never accepts a new
        // generation paired with an old PID, even across retirement and reuse.
        let version = self.version.load(Ordering::SeqCst);
        let pid = version as u32;
        if pid == 0 {
            return None;
        }
        let identity = ProcessIdentity {
            pid,
            generation: self.fork_generation.load(Ordering::SeqCst),
        };
        probe();
        (self.version.load(Ordering::SeqCst) == version)
            .then_some(SharedChildSnapshot { version, identity })
    }

    fn insert(&self, identity: ProcessIdentity) -> bool {
        self.insert_probed(identity, || {})
    }

    fn insert_probed(&self, identity: ProcessIdentity, probe: impl FnOnce()) -> bool {
        let version = self.version.load(Ordering::SeqCst);
        if version as u32 != 0 || version >> 32 == u32::MAX as u64 {
            return false;
        }
        // All publishers sharing an address space have the same fork generation:
        // atfork changes only a copying child's private memory. Competing stores
        // therefore agree, even if a publisher loses the CAS. Publish the PID
        // last, with no reservation that a killed child could leave stranded.
        self.fork_generation
            .store(identity.generation, Ordering::SeqCst);
        probe();
        self.version
            .compare_exchange(
                version,
                version | u64::from(identity.pid),
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
    }

    fn retire(&self, snapshot: SharedChildSnapshot) -> bool {
        self.version
            .compare_exchange(
                snapshot.version,
                ((snapshot.version >> 32) + 1) << 32,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
    }
}

#[cfg(test)]
std::thread_local! {
    static TEST_PID: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

fn current_pid() -> u32 {
    #[cfg(test)]
    if let Some(pid) = TEST_PID.with(|p| p.get()) {
        return pid;
    }
    std::process::id()
}

fn mark_identity(
    slots: &[SharedChildSlot],
    identity: ProcessIdentity,
) -> Result<(), SharedChildTableFull> {
    if check_identity(slots, identity).is_err() {
        return Ok(());
    }
    for slot in slots {
        if let Some(snapshot) = slot.snapshot() {
            if snapshot.identity == identity {
                return Ok(());
            }
            // A different fork generation belongs to an inherited copying-fork
            // snapshot, never a child still sharing this address space. Reclaim
            // it so an inherited full table cannot exhaust the descendant.
            if snapshot.identity.generation != identity.generation {
                slot.retire(snapshot);
            }
        }
        if slot.insert(identity) {
            return Ok(());
        }
        if slot.snapshot().is_some_and(|s| s.identity == identity) {
            return Ok(());
        }
    }
    Err(SharedChildTableFull)
}

fn retire_identity(slots: &[SharedChildSlot], identity: ProcessIdentity) -> SharedChildRetirement {
    let mut result = SharedChildRetirement::NotFound;
    for slot in slots {
        if let Some(snapshot) = slot.snapshot() {
            if snapshot.identity == identity && slot.retire(snapshot) {
                // Concurrent marks can choose separate vacant slots if other
                // children retire during the scan. Retire every copy after detachment.
                result = SharedChildRetirement::Retired;
            }
        }
    }
    result
}

fn check_identity(
    slots: &[SharedChildSlot],
    identity: ProcessIdentity,
) -> Result<(), SharedAddressSpaceChild> {
    if slots
        .iter()
        .any(|slot| slot.snapshot().is_some_and(|s| s.identity == identity))
    {
        Err(SharedAddressSpaceChild)
    } else {
        Ok(())
    }
}

/// Disable JIT code allocation, compilation and registration for the calling
/// process identity, across all its threads, without disabling its shared-VM parent.
/// Call immediately on child entry, before any engine use or child thread starts.
/// The child must have its own host stack and TLS; it must not run inherited
/// engine destructors. Lookups and the step-one interpreter remain available.
///
/// Uses a fixed lock-free table, with no allocation, TLS access, fork-handler
/// registration or inherited mutex in production. The parent must initialize
/// fork tracking through [`crate::Vm::child_view`] before creating the child. At most
/// 1024 markers can be live per address space. Repeated calls for a marked child
/// succeed. After definitive child exit/detachment, the parent must call
/// [`retire_shared_address_space_child`] to reclaim its slot before PID reuse.
/// Copying-fork descendants ignore inherited markers through their fork generation.
/// On table exhaustion, exit/exec the child without engine use; the parent is unaffected.
/// Marking must precede JIT use, rather than racing an already active compiler.
pub fn mark_shared_address_space_child() -> Result<(), SharedChildTableFull> {
    // Raw-syscall shared-VM children do not run pthread_atfork handlers. Their
    // generation is the parent's unchanged shared atomic, both when marking and
    // checking admission (ordinary fork handlers change only the copying child's
    // private address space). Thus the parent can also retire using its generation.
    mark_identity(&SHARED_CHILDREN, ProcessIdentity::untracked())
}

/// Retire the marker for `pid` in the calling parent's fork generation.
/// Call from the parent only after definitive child exit or detachment from the
/// shared address space, and before reusing the PID. The child must first call
/// [`mark_shared_address_space_child`] before any engine use. Do not race retirement
/// with child marking or engine use: retirement permits JIT admission again.
///
/// Returns [`SharedChildRetirement::Retired`] if a marker was removed, or
/// [`SharedChildRetirement::NotFound`] if none matched. Slot versions prevent a
/// stale snapshot from retiring a reused slot. Lock-free, allocation-free and
/// async-signal-safe; no TLS access or fork-handler registration in production.
pub fn retire_shared_address_space_child(pid: u32) -> SharedChildRetirement {
    retire_identity(
        &SHARED_CHILDREN,
        ProcessIdentity {
            pid,
            ..ProcessIdentity::untracked()
        },
    )
}

/// Check admission before touching any process-owned JIT storage or locks.
#[doc(hidden)]
pub fn check_jit_allowed() -> Result<(), SharedAddressSpaceChild> {
    check_identity(&SHARED_CHILDREN, ProcessIdentity::untracked())
}

/// Identity shared by process-owned JIT storage and metadata.
///
/// The fork generation changes in every copying-fork child, including children
/// that never access the JIT. PID reuse in a later descendant cannot revive
/// inherited state. Raw-syscall shared-address-space children retain it.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessIdentity {
    pid: u32,
    generation: u64,
}

impl ProcessIdentity {
    /// Initialize fork tracking before publishing any process-owned state.
    pub fn current() -> Self {
        #[cfg(unix)]
        {
            static REGISTER: std::sync::Once = std::sync::Once::new();
            extern "C" fn child() {
                // Only a lock-free atomic operation is permitted in this handler.
                FORK_GENERATION.fetch_add(1, Ordering::Relaxed);
            }
            REGISTER.call_once(|| {
                unsafe extern "C" {
                    fn pthread_atfork(
                        prepare: Option<extern "C" fn()>,
                        parent: Option<extern "C" fn()>,
                        child: Option<extern "C" fn()>,
                    ) -> std::ffi::c_int;
                }
                // SAFETY: the child callback has static lifetime and touches only
                // an AtomicU64; no locks, allocation, or inherited runtime state.
                let result = unsafe { pthread_atfork(None, None, Some(child)) };
                assert_eq!(result, 0, "could not register JIT fork generation handler");
            });
        }
        Self::untracked()
    }

    fn untracked() -> Self {
        Self {
            pid: current_pid(),
            generation: FORK_GENERATION.load(Ordering::Relaxed),
        }
    }
}

static EMPTY_CODE_MAP: CodeMap = CodeMap::new();
struct ProcessCodeMap {
    owner: ProcessIdentity,
    map: CodeMap,
}
static CODE_MAP: AtomicPtr<ProcessCodeMap> = AtomicPtr::new(ptr::null_mut());

// Signal readers only load a retained snapshot. Inherited default-provider code
// can still use its metadata until the child starts registering new code.
fn code_map() -> &'static CodeMap {
    let current = CODE_MAP.load(Ordering::Acquire);
    if current.is_null() {
        &EMPTY_CODE_MAP
    } else {
        // SAFETY: published process maps are retained for the process lifetime.
        unsafe { &(*current).map }
    }
}

// Cold APIs must reject inherited maps before touching their writer mutex.
fn owned_code_map(slot: &AtomicPtr<ProcessCodeMap>) -> Option<&'static CodeMap> {
    check_jit_allowed().ok()?;
    let current = slot.load(Ordering::Acquire);
    if current.is_null() {
        return None;
    }
    let owner = ProcessIdentity::current();
    // SAFETY: published maps and their immutable identities are retained.
    unsafe { ((*current).owner == owner).then(|| &(*current).map) }
}

fn writer_code_map() -> Result<&'static CodeMap, CodeMapFull> {
    writer_code_map_in(&CODE_MAP)
}

// New engines can reuse addresses from non-inherited arenas. Replace the whole
// map without carrying parent locks or reader counts into the child's writer.
fn writer_code_map_in(slot: &AtomicPtr<ProcessCodeMap>) -> Result<&'static CodeMap, CodeMapFull> {
    check_jit_allowed().map_err(|_| CodeMapFull)?;
    let owner = ProcessIdentity::current();
    loop {
        let old = slot.load(Ordering::Acquire);
        // SAFETY: published maps and their immutable identities are retained.
        if !old.is_null() && unsafe { (*old).owner == owner } {
            // SAFETY: the map remains live for every reader/writer.
            return Ok(unsafe { &(*old).map });
        }
        let new = Box::into_raw(Box::new(ProcessCodeMap {
            owner,
            map: CodeMap::new(),
        }));
        if slot
            .compare_exchange(old, new, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            // SAFETY: the winning map is published and retained permanently.
            return Ok(unsafe { &(*new).map });
        }
        // SAFETY: this losing candidate was never published.
        unsafe { drop(Box::from_raw(new)) };
    }
}

/// Process-wide retained allocations, including deferred reader versions.
/// Inherited maps contribute zero bytes in a fork child.
pub fn memory_bytes() -> u64 {
    memory_stats().total()
}

/// Process-wide retained allocation breakdown.
/// A fork child sees an empty map until its first registration.
pub fn memory_stats() -> MemoryStats {
    owned_code_map(&CODE_MAP).map_or_else(MemoryStats::default, CodeMap::memory_stats)
}

/// Remove a retired unit after execution quiescence (see [`CodeMap::unregister`]).
/// Inherited entries are left alone in a fork child; returns false for them.
pub fn unregister(start: usize, code_len: u32) -> bool {
    owned_code_map(&CODE_MAP).is_some_and(|map| map.unregister(start, code_len))
}

/// Remove a retired range and obtain its signal-reader completion token.
/// Execution quiescence is a caller prerequisite (see [`CodeMap::unregister`]).
/// Inherited entries are left alone in a fork child.
pub fn unregister_with_completion(start: usize, code_len: u32) -> Option<RangeRemoval<'static>> {
    owned_code_map(&CODE_MAP)?.unregister_with_completion(start, code_len)
}

/// Register a compiled function in the process-global map (see [`CodeMap::register`]).
pub fn register(
    start: usize,
    code_len: u32,
    table: Box<[(u32, u32)]>,
    guest_rips: Box<[u64]>,
) -> Result<(), CodeMapFull> {
    writer_code_map()?.register(start, code_len, table, guest_rips)
}

/// Test-only traversal hook called while the process-global reader is held.
/// A callback used in a signal handler must itself be async-signal-safe.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn lookup_probed_for_test(pc: usize, visit: impl FnMut()) -> Option<u64> {
    code_map().lookup_probed(pc, visit)
}

/// Look a host PC up in the process-global map (see [`CodeMap::lookup`]).
pub fn lookup(pc: usize) -> Option<u64> {
    code_map().lookup(pc)
}

/// Register a function and its guest trap sites in the process-global map.
pub fn register_with_traps(
    start: usize,
    code_len: u32,
    table: Box<[(u32, u32)]>,
    guest_rips: Box<[u64]>,
    traps: Vec<GuestTrapSite>,
) -> Result<(), CodeMapFull> {
    writer_code_map()?.register_with_traps(start, code_len, table, guest_rips, traps)
}

/// Resolve an exact faulting PC in the process-global map.
pub fn lookup_trap(pc: usize) -> Option<GuestTrapSite> {
    code_map().lookup_trap(pc)
}

/// Register immutable recovery metadata alongside a compiled function.
pub fn register_with_recovery(
    start: usize,
    code_len: u32,
    table: Box<[(u32, u32)]>,
    guest_rips: Box<[u64]>,
    traps: Vec<GuestTrapSite>,
    recipe: Option<FrameRecipe>,
) -> Result<(), CodeMapFull> {
    writer_code_map()?.register_with_recovery(start, code_len, table, guest_rips, traps, recipe)
}

/// Publish cold per-instruction descriptors with the function and transfer table.
/// Existing registration APIs publish no descriptors and retain compatibility.
#[allow(clippy::too_many_arguments)]
pub fn register_with_fault_info(
    start: usize,
    code_len: u32,
    table: Box<[(u32, u32)]>,
    guest_rips: Box<[u64]>,
    traps: Vec<GuestTrapSite>,
    recipe: Option<FrameRecipe>,
    instructions: Vec<crate::fault::InstructionFaultInfo>,
) -> Result<(), CodeMapFull> {
    writer_code_map()?.register_with_fault_info(
        start,
        code_len,
        table,
        guest_rips,
        traps,
        recipe,
        instructions,
    )
}

/// Publish execution identity alongside the existing fault descriptors and sites.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn register_with_fault_path(
    start: usize,
    code_len: u32,
    table: Box<[(u32, u32)]>,
    guest_rips: Box<[u64]>,
    traps: Vec<GuestTrapSite>,
    recipe: Option<FrameRecipe>,
    instructions: Vec<crate::fault::InstructionFaultInfo>,
    unit: FaultUnit,
) -> Result<(), CodeMapFull> {
    writer_code_map()?.register_with_fault_path(
        start,
        code_len,
        table,
        guest_rips,
        traps,
        recipe,
        instructions,
        Some(unit),
    )
}

#[cold]
pub(crate) fn fault_path(pc: usize, rip: crate::Knowledge<u64>, helper: bool) -> crate::FaultPath {
    use crate::{FaultPath, HelperCaller};
    let guard = code_map().read();
    let Some(entry) = guard.find_entry(pc, &mut || {}) else {
        return FaultPath::Unknown;
    };
    let caller = match entry.unit {
        Some(FaultUnit::Block) => HelperCaller::CompiledBlock { host_pc: pc },
        Some(FaultUnit::Region { entry_rip }) => HelperCaller::Region {
            entry_rip,
            host_pc: pc,
        },
        None => return FaultPath::Unknown,
    };
    if helper {
        let family = entry
            .instructions
            .iter()
            .find(|i| crate::Knowledge::Known(i.rip) == rip)
            .and_then(|i| i.shared.info.helper);
        return family.map_or(FaultPath::Unknown, |family| FaultPath::Helper {
            family,
            caller,
        });
    }
    let site = code_map().lookup_trap(pc);
    match caller {
        HelperCaller::CompiledBlock { host_pc } => FaultPath::CompiledBlock { host_pc, site },
        HelperCaller::Region { entry_rip, host_pc } => FaultPath::Region {
            entry_rip,
            host_pc,
            site,
        },
        _ => unreachable!(),
    }
}

/// Cold lookup by function/site PC and full-width instruction identity.
/// Returns an owned descriptor so removal cannot invalidate the result. This
/// clone can allocate; unlike recovery lookup, this is not a signal-handler API.
#[doc(hidden)]
pub fn lookup_fault_info(pc: usize, rip: u64) -> Option<crate::fault::InstructionFaultInfo> {
    code_map()
        .read()
        .find_entry(pc, &mut || {})?
        .instructions
        .iter()
        .find(|i| i.rip == rip)
        .map(|i| {
            let mut info = i.shared.info.clone();
            info.rip = i.rip;
            info
        })
}

/// Exact transfer and one-frame unwind recipe, acquired from the immutable map.
pub fn lookup_recovery(pc: usize) -> Option<(GuestTrapSite, FrameRecipe)> {
    code_map().lookup_recovery(pc)
}

/// Whether an address belongs to any registered compiled function, even one with
/// no source locations, transfer records, or supported unwind recipe.
pub fn contains(pc: usize) -> bool {
    code_map().read().find_entry(pc, &mut || {}).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recipe() -> FrameRecipe {
        FrameRecipe {
            prologue_end: 0,
            return_auth: 0,
            caller_sp: 16,
            saved_fp: 0,
            saved_return: 8,
            gpr: [None; 10],
            simd: [None; 8],
        }
    }

    fn with_test_pid<T>(pid: u32, f: impl FnOnce() -> T) -> T {
        struct Reset(Option<u32>);
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_PID.with(|p| p.set(self.0));
            }
        }
        let _reset = Reset(TEST_PID.with(|p| p.replace(Some(pid))));
        f()
    }

    #[test]
    fn shared_child_marker_preserves_parent_map_and_step_interpreter() {
        let parent = ProcessIdentity::current();
        let start = usize::MAX / 2;
        let site = GuestTrapSite {
            host_offset: 4,
            guest_rip: 7,
            access: GuestAccessKind::Read,
            width: 8,
        };
        register_with_fault_path(
            start,
            16,
            Box::new([(0, 0)]),
            Box::new([7]),
            vec![site],
            Some(recipe()),
            Vec::new(),
            FaultUnit::Block,
        )
        .unwrap();
        let pointer = CODE_MAP.load(Ordering::Acquire);
        let map = writer_code_map().unwrap();
        let root = map.root.load(Ordering::SeqCst);
        let mut vm = crate::Vm::new(crate::VmConfig::flat(0x4000));
        vm.map(0x1000, 0x1000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x1000, &[0xb8, 42, 0, 0, 0, 0x0f, 0x05])
            .unwrap();
        let view = vm.child_view(crate::CpuMode::Long64);
        let mut arena = crate::ChildArena::new(16);
        // A PID outside the host's signed pid_t range cannot mark a real test process.
        let child_pid = u32::MAX;
        let marked = std::sync::Barrier::new(2);
        let checked_parent = std::sync::Barrier::new(2);
        // Refusal must precede even a locked parent writer, including registration
        // with invalid inputs that would panic if it reached the normal writer.
        let lock = map.len.lock().unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                with_test_pid(child_pid, || {
                    let child = ProcessIdentity::current();
                    assert_ne!(child.pid, parent.pid);
                    assert_eq!(child.generation, parent.generation);
                    mark_shared_address_space_child().unwrap();
                    mark_shared_address_space_child().unwrap();
                    assert_eq!(check_jit_allowed(), Err(SharedAddressSpaceChild));
                    marked.wait();
                    checked_parent.wait();
                    assert!(matches!(writer_code_map(), Err(CodeMapFull)));
                    assert_eq!(
                        register(start + 32, 16, Box::new([(0, 9)]), Box::new([])),
                        Err(CodeMapFull)
                    );
                    assert_eq!(
                        register_with_traps(start + 32, 16, Box::new([]), Box::new([]), vec![]),
                        Err(CodeMapFull)
                    );
                    assert_eq!(
                        register_with_recovery(
                            start + 32,
                            16,
                            Box::new([]),
                            Box::new([]),
                            vec![],
                            None
                        ),
                        Err(CodeMapFull)
                    );
                    assert_eq!(
                        register_with_fault_info(
                            start + 32,
                            16,
                            Box::new([]),
                            Box::new([]),
                            vec![],
                            None,
                            vec![]
                        ),
                        Err(CodeMapFull)
                    );
                    assert_eq!(
                        register_with_fault_path(
                            start + 32,
                            16,
                            Box::new([]),
                            Box::new([]),
                            vec![],
                            None,
                            vec![],
                            FaultUnit::Block
                        ),
                        Err(CodeMapFull)
                    );
                    assert!(!unregister(start, 16));
                    assert_eq!(memory_bytes(), 0);
                    assert_eq!(lookup(start + 4), Some(7));
                    assert_eq!(lookup_recovery(start + 4), Some((site, recipe())));
                    assert!(contains(start + 4));
                    assert!(
                        matches!(fault_path(start + 4, crate::Knowledge::Known(7), false),
                    crate::FaultPath::CompiledBlock { host_pc, site: Some(found) }
                    if host_pc == start + 4 && found == site)
                    );
                    let mut cpu = crate::CpuState {
                        rip: 0x1000,
                        ..Default::default()
                    };
                    assert!(matches!(
                        crate::child::step(&view, &mut cpu, &mut arena),
                        crate::ChildStep::Continue
                    ));
                    assert_eq!(cpu.gpr[0], 42);
                    assert!(matches!(
                        crate::child::step(&view, &mut cpu, &mut arena),
                        crate::ChildStep::Syscall { .. }
                    ));
                })
            });
            marked.wait();
            assert_eq!(check_jit_allowed(), Ok(()));
            assert_eq!(ProcessIdentity::current(), parent);
            assert_eq!(lookup_trap(start + 4), Some(site));
            checked_parent.wait();
        });
        drop(lock);
        // Another thread reporting the same child identity sees the live mark.
        std::thread::spawn(move || {
            with_test_pid(child_pid, || {
                assert_eq!(check_jit_allowed(), Err(SharedAddressSpaceChild));
            })
        })
        .join()
        .unwrap();
        assert_eq!(
            retire_shared_address_space_child(child_pid),
            SharedChildRetirement::Retired
        );
        assert_eq!(
            retire_shared_address_space_child(child_pid),
            SharedChildRetirement::NotFound
        );
        with_test_pid(child_pid, || assert_eq!(check_jit_allowed(), Ok(())));
        assert_eq!(CODE_MAP.load(Ordering::Acquire), pointer);
        assert_eq!(map.root.load(Ordering::SeqCst), root);
        assert_eq!(lookup(start + 32), None);
        assert_eq!(check_jit_allowed(), Ok(()));
        register(start + 32, 16, Box::new([(0, 0)]), Box::new([9])).unwrap();
        assert_eq!(lookup(start + 32), Some(9));
        assert_eq!(lookup(start + 4), Some(7));
        assert!(unregister(start, 16));
        assert!(unregister(start + 32, 16));
    }

    #[test]
    fn shared_child_table_exhaustion_then_retirement_allows_new_child() {
        let slots = [const { SharedChildSlot::new() }; SHARED_CHILD_SLOTS];
        let identity = |pid| ProcessIdentity { pid, generation: 7 };
        for pid in 1..=SHARED_CHILD_SLOTS as u32 {
            assert_eq!(mark_identity(&slots, identity(pid)), Ok(()));
        }
        let next = identity(SHARED_CHILD_SLOTS as u32 + 1);
        assert_eq!(mark_identity(&slots, next), Err(SharedChildTableFull));
        assert_eq!(mark_identity(&slots, identity(1)), Ok(()));
        assert_eq!(
            retire_identity(&slots, next),
            SharedChildRetirement::NotFound
        );
        assert_eq!(
            retire_identity(&slots, identity(1)),
            SharedChildRetirement::Retired
        );
        assert_eq!(mark_identity(&slots, next), Ok(()));
        assert_eq!(check_identity(&slots, next), Err(SharedAddressSpaceChild));
        assert_eq!(check_identity(&slots, identity(1)), Ok(()));
        for pid in 2..=SHARED_CHILD_SLOTS as u32 {
            assert_eq!(
                check_identity(&slots, identity(pid)),
                Err(SharedAddressSpaceChild)
            );
        }
        // A full inherited table must also leave room for a descendant's child.
        let descendant_child = ProcessIdentity {
            generation: 8,
            ..next
        };
        assert_eq!(check_identity(&slots, descendant_child), Ok(()));
        assert_eq!(mark_identity(&slots, descendant_child), Ok(()));
        assert_eq!(
            check_identity(&slots, descendant_child),
            Err(SharedAddressSpaceChild)
        );
    }

    #[test]
    fn shared_child_concurrent_marks_are_all_retired() {
        let slots = [const { SharedChildSlot::new() }; 2];
        let identity = ProcessIdentity {
            pid: 1,
            generation: 7,
        };
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| assert_eq!(mark_identity(&slots, identity), Ok(())));
            }
        });
        assert_eq!(
            check_identity(&slots, identity),
            Err(SharedAddressSpaceChild)
        );
        assert_eq!(
            retire_identity(&slots, identity),
            SharedChildRetirement::Retired
        );
        assert!(slots.iter().all(|slot| slot.snapshot().is_none()));
    }

    #[test]
    fn copying_descendant_pid_reuse_ignores_inherited_shared_child_marker() {
        let slots = [SharedChildSlot::new()];
        let rfmem_child = ProcessIdentity {
            pid: 42,
            generation: 7,
        };
        mark_identity(&slots, rfmem_child).unwrap();
        // RFMEM bypasses atfork and observes the parent's generation unchanged.
        assert_eq!(
            check_identity(&slots, rfmem_child),
            Err(SharedAddressSpaceChild)
        );
        // A copying fork's atfork child handler bumps its private generation.
        let descendant = ProcessIdentity {
            generation: 8,
            ..rfmem_child
        };
        assert_eq!(check_identity(&slots, descendant), Ok(()));
        assert_eq!(
            retire_identity(&slots, descendant),
            SharedChildRetirement::NotFound
        );
        assert_eq!(
            check_identity(&slots, rfmem_child),
            Err(SharedAddressSpaceChild)
        );
    }

    #[test]
    fn shared_child_slot_versions_reject_aba_reads_and_retirements() {
        let slots = [SharedChildSlot::new()];
        let identity = ProcessIdentity {
            pid: 42,
            generation: 7,
        };
        mark_identity(&slots, identity).unwrap();
        let stale = slots[0].snapshot().unwrap();
        let read = slots[0].snapshot_probed(|| {
            assert_eq!(
                retire_identity(&slots, identity),
                SharedChildRetirement::Retired
            );
            // Reuse with the exact same identity still has a different slot version.
            mark_identity(&slots, identity).unwrap();
        });
        assert!(read.is_none());
        assert!(!slots[0].retire(stale));
        assert_ne!(slots[0].snapshot().unwrap().version, stale.version);
        assert_eq!(
            check_identity(&slots, identity),
            Err(SharedAddressSpaceChild)
        );
    }

    #[test]
    fn interrupted_shared_child_publication_leaves_slot_available() {
        let slot = SharedChildSlot::new();
        let interrupted = ProcessIdentity {
            pid: 42,
            generation: 7,
        };
        let other = ProcessIdentity {
            pid: 43,
            ..interrupted
        };
        assert!(!slot.insert_probed(interrupted, || {
            assert!(slot.snapshot().is_none());
            assert!(slot.insert(other));
        }));
        assert_eq!(slot.snapshot().unwrap().identity, other);
    }

    #[test]
    fn shared_child_slot_version_never_wraps() {
        let slot = SharedChildSlot::new();
        slot.version
            .store((u32::MAX as u64 - 1) << 32, Ordering::SeqCst);
        let identity = ProcessIdentity {
            pid: 42,
            generation: 7,
        };
        assert!(slot.insert(identity));
        assert!(slot.retire(slot.snapshot().unwrap()));
        assert!(!slot.insert(identity));
        assert!(slot.snapshot().is_none());
    }

    #[test]
    fn skipped_fork_generations_with_reused_pid_replace_locked_map() {
        let owner = ProcessIdentity::current();
        let inherited = Box::into_raw(Box::new(ProcessCodeMap {
            owner: ProcessIdentity {
                pid: owner.pid,
                generation: owner.generation.wrapping_sub(2),
            },
            map: CodeMap::new(),
        }));
        // SAFETY: this test retains the inherited map for all local operations.
        let inherited_map = unsafe { &(*inherited).map };
        inherited_map
            .register(0x1000, 16, Box::new([(0, 0)]), Box::new([7]))
            .unwrap();
        let slot = AtomicPtr::new(inherited);
        let guard = inherited_map.len.lock().unwrap();
        // Cold APIs must reject this identity before trying the inherited lock.
        assert!(owned_code_map(&slot).is_none());
        let fresh = writer_code_map_in(&slot).unwrap();
        assert!(!std::ptr::eq(fresh, inherited_map));
        assert_eq!(fresh.lookup(0x1000), None);
        fresh
            .register(0x2000, 16, Box::new([(0, 0)]), Box::new([9]))
            .unwrap();
        assert_eq!(owned_code_map(&slot).unwrap().lookup(0x2000), Some(9));
        assert_eq!(inherited_map.lookup(0x1000), Some(7));
        drop(guard);
        // SAFETY: no readers or references are used after these local maps drop.
        unsafe {
            drop(Box::from_raw(inherited));
            drop(Box::from_raw(slot.load(Ordering::Relaxed)));
        }
    }

    #[test]
    fn signal_like_lookup_at_each_publication_boundary() {
        let map = CodeMap::new();
        map.register_with_recovery(
            0x1000,
            16,
            Box::new([(0, 0)]),
            Box::new([7]),
            vec![GuestTrapSite {
                host_offset: 4,
                guest_rip: 7,
                access: GuestAccessKind::Write,
                width: 8,
            }],
            Some(recipe()),
        )
        .unwrap();
        let mut writer = map.len.lock().unwrap();
        let old_root = writer.root.as_ref().unwrap().clone();
        let new_root = Node::new(old_root.entry.clone(), None, None);
        let mut calls = 0;
        // These callbacks run with the writer mutex held, before and after the
        // atomic swap, retirement, and reclamation, just like an interrupt.
        map.publish_probed(&mut writer, Some(new_root), || {
            calls += 1;
            assert_eq!(map.lookup(0x1004), Some(7));
            let nested = map.read();
            assert!(nested.find_entry(0x1004, &mut || {}).is_some());
            let (site, recovered) = map.lookup_recovery(0x1004).unwrap();
            assert_eq!(site.width, 8);
            assert_eq!(recovered, recipe());
        });
        assert_eq!(calls, 4);
    }

    #[test]
    fn paused_reader_keeps_removed_payload_until_grace_and_allows_address_reuse() {
        use std::sync::Barrier;
        let map = CodeMap::new();
        map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([7]))
            .unwrap();
        let arrived = Barrier::new(2);
        let resume = Barrier::new(2);
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let mut paused = false;
                assert_eq!(
                    map.lookup_probed(0x1000, || {
                        if !paused {
                            paused = true;
                            arrived.wait();
                            resume.wait();
                        }
                    }),
                    Some(7)
                );
            });
            arrived.wait();
            assert!(map.unregister(0x1000, 16));
            assert_eq!(map.lookup(0x1000), None);
            map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([99]))
                .unwrap();
            assert_eq!(map.lookup(0x1000), Some(99));
            assert!(map.memory_stats().nodes > arc_bytes::<Node>() as u64);
            resume.wait();
            reader.join().unwrap();
        });
        assert_eq!(map.memory_stats().nodes, arc_bytes::<Node>() as u64);
        assert!(map.unregister(0x1000, 16));
        let stats = map.memory_stats();
        assert_eq!(
            stats.nodes
                + stats.entries
                + stats.sources
                + stats.traps
                + stats.recipes
                + stats.instructions,
            0
        );
    }

    #[test]
    fn overlapping_readers_reclaim_retired_metadata_without_global_quiescence() {
        let map = CodeMap::new();
        map.register_with_recovery(
            0x2000,
            16,
            Box::new([(0, 0)]),
            Box::new([42]),
            vec![GuestTrapSite {
                host_offset: 4,
                guest_rip: 42,
                access: GuestAccessKind::Read,
                width: 8,
            }],
            Some(recipe()),
        )
        .unwrap();
        let live_bytes = map.memory_stats();
        let mut reader = map.read();
        for generation in 0..128 {
            map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([generation]))
                .unwrap();
            let next = map.read();
            drop(reader);
            reader = next;
            map.memory_stats();
            let old = reader.find_entry(0x1000, &mut || {}).unwrap();
            assert!(map.unregister(0x1000, 16));
            let next = map.read();
            assert!(next.find_entry(0x1000, &mut || {}).is_none());
            assert_eq!(old.metadata.source(0), Some(generation));
            assert!(map.memory_stats().entries > live_bytes.entries);
            drop(reader);
            reader = next;
            // At least one guard has existed throughout the cycle. Fresh readers
            // in the new epoch must not retain the preceding generation.
            let stats = map.memory_stats();
            assert_eq!(stats.nodes, live_bytes.nodes);
            assert_eq!(stats.entries, live_bytes.entries);
            assert_eq!(stats.sources, live_bytes.sources);
            assert_eq!(stats.traps, live_bytes.traps);
            assert_eq!(stats.recipes, live_bytes.recipes);
            let (site, frame) = map.lookup_recovery(0x2004).unwrap();
            assert_eq!(site.guest_rip, 42);
            assert_eq!(frame, recipe());
        }
    }

    #[test]
    fn reader_entry_tolerates_publication_at_each_handshake_boundary() {
        for boundary in 0..3 {
            let map = CodeMap::new();
            map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([7]))
                .unwrap();
            let mut interrupted = false;
            let guard = map.read_probed(|at| {
                if at == boundary && !interrupted {
                    interrupted = true;
                    assert!(map.unregister(0x1000, 16));
                    map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([99]))
                        .unwrap();
                }
            });
            assert!(interrupted);
            assert_eq!(
                guard
                    .find_entry(0x1000, &mut || {})
                    .unwrap()
                    .metadata
                    .source(0),
                Some(99)
            );
            assert!(map.unregister(0x1000, 16));
            assert!(map.memory_stats().entries > 0);
            drop(guard);
            assert_eq!(map.memory_stats().entries, 0);
            assert!(map.readers.iter().all(|c| c.load(Ordering::SeqCst) == 0));
        }
    }

    #[test]
    fn reader_entry_falls_back_once_under_continuous_publication() {
        for boundary in 0..2 {
            let map = CodeMap::new();
            map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([7]))
                .unwrap();
            let mut probes = Vec::new();
            let mut next = 0x2000;
            let guard = map.read_probed(|at| {
                probes.push(at);
                assert_eq!(probes.iter().filter(|&&at| at == 0).count(), 1);
                if at == boundary || at == 3 || at == 4 {
                    for _ in 0..16 {
                        // One publication at the handshake forces a switch;
                        // churn during fallback cannot force another validation.
                        map.register(next, 16, Box::new([(0, 0)]), Box::new([next as u64]))
                            .unwrap();
                        next += 0x20;
                        if at == boundary {
                            break;
                        }
                    }
                }
                if at == 4 {
                    assert!(map.readers.iter().all(|c| c.load(Ordering::SeqCst) == 1));
                }
            });
            assert_eq!(probes, [0, 1, 3, 4, 2]);
            assert!(guard.both);
            let latest = next - 0x20;
            let entry = guard.find_entry(latest, &mut || {}).unwrap();
            assert_eq!(entry.metadata.source(0), Some(latest as u64));
            let removal = map.unregister_with_completion(latest, 16).unwrap();
            assert!(!removal.is_complete());
            assert_eq!(map.lookup(latest), None);
            let retained = map.memory_stats().entries;
            assert_eq!(entry.metadata.source(0), Some(latest as u64));
            drop(guard);
            assert!(removal.is_complete());
            assert_eq!(
                map.memory_stats().entries,
                retained - arc_bytes::<Entry>() as u64
            );
            assert!(map.readers.iter().all(|c| c.load(Ordering::SeqCst) == 0));
        }
    }

    #[test]
    fn delayed_reader_selection_can_cross_multiple_epoch_switches() {
        let map = CodeMap::new();
        map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([0]))
            .unwrap();
        let initial_epoch = map.reader_epoch.load(Ordering::SeqCst);
        let mut interrupted = false;
        let guard = map.read_probed(|at| {
            if at == 0 && !interrupted {
                interrupted = true;
                for generation in 1..5 {
                    assert!(map.unregister(0x1000, 16));
                    map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([generation]))
                        .unwrap();
                }
                assert_eq!(map.reader_epoch.load(Ordering::SeqCst), initial_epoch);
            }
        });
        let entry = guard.find_entry(0x1000, &mut || {}).unwrap();
        assert_eq!(entry.metadata.source(0), Some(4));
        assert!(map.unregister(0x1000, 16));
        assert_eq!(entry.metadata.source(0), Some(4));
        drop(guard);
        assert_eq!(map.memory_stats().entries, 0);
    }

    #[test]
    fn reader_of_pending_root_is_protected_by_the_preceding_batch() {
        let map = CodeMap::new();
        map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([7]))
            .unwrap();
        map.register(0x2000, 16, Box::new([(0, 0)]), Box::new([42]))
            .unwrap();
        let guard = map.read_probed(|at| {
            if at == 2 {
                assert!(map.unregister(0x1000, 16));
                map.register(0x3000, 16, Box::new([(0, 0)]), Box::new([99]))
                    .unwrap();
            }
        });
        // This guard selected the old counter but loaded a root published after
        // the switch. Its root must survive retirement into the pending batch.
        let entry = guard.find_entry(0x3000, &mut || {}).unwrap();
        assert!(map.unregister(0x3000, 16));
        assert_eq!(map.memory_stats().entries, 3 * arc_bytes::<Entry>() as u64);
        assert_eq!(entry.metadata.source(0), Some(99));
        assert_eq!(map.lookup(0x3000), None);
        drop(guard);
        assert_eq!(map.memory_stats().entries, arc_bytes::<Entry>() as u64);
    }

    #[test]
    fn nested_signal_like_lookup_at_each_reader_epoch_switch_boundary() {
        let map = CodeMap::new();
        map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([7]))
            .unwrap();
        map.register(0x2000, 16, Box::new([(0, 0)]), Box::new([42]))
            .unwrap();
        let reader = map.read();
        assert!(map.unregister(0x1000, 16));
        // Queue another publication while the old counter is still pinned.
        map.register(0x3000, 16, Box::new([(0, 0)]), Box::new([99]))
            .unwrap();
        drop(reader);
        let mut writer = map.len.lock().unwrap();
        let mut calls = 0;
        map.reclaim_probed(&mut writer, || {
            calls += 1;
            let outer = map.read();
            assert_eq!(map.lookup(0x1000), None);
            assert_eq!(map.lookup(0x2000), Some(42));
            assert_eq!(map.lookup(0x3000), Some(99));
            assert!(outer.find_entry(0x2000, &mut || {}).is_some());
        });
        assert_eq!(calls, 3);
    }

    #[test]
    fn removal_completion_covers_pending_roots_and_ignores_later_readers() {
        let map = CodeMap::new();
        map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([7]))
            .unwrap();
        let old = map.read();
        map.register(0x2000, 16, Box::new([(0, 0)]), Box::new([42]))
            .unwrap();
        let pending = map.read();
        let removed = pending.find_entry(0x2000, &mut || {}).unwrap();
        let token = map.unregister_with_completion(0x2000, 16).unwrap();
        assert!(!token.is_complete());
        drop(old);
        assert!(!token.is_complete(), "the second batch still has a reader");
        let later = map.read();
        assert!(later.find_entry(0x2000, &mut || {}).is_none());
        assert_eq!(removed.metadata.source(0), Some(42));
        drop(pending);
        assert!(
            token.is_complete(),
            "later readers cannot extend this batch"
        );
        assert_eq!(map.memory_stats().entries, arc_bytes::<Entry>() as u64);

        // Reuse the metadata range while keeping the old token. It identifies
        // the removal version, not the address or a subsequent removal batch.
        map.register(0x2000, 16, Box::new([(0, 0)]), Box::new([99]))
            .unwrap();
        let replacement_reader = map.read();
        let next = map.unregister_with_completion(0x2000, 16).unwrap();
        assert!(token.is_complete());
        assert!(!next.is_complete());
        assert_eq!(
            replacement_reader
                .find_entry(0x2000, &mut || {})
                .unwrap()
                .metadata
                .source(0),
            Some(99)
        );
        drop(later);
        assert!(!next.is_complete());
        drop(replacement_reader);
        assert!(next.is_complete());
        assert!(token.is_complete());
    }

    #[test]
    fn removal_completion_releases_metadata_with_bounded_bookkeeping() {
        let map = CodeMap::new();
        assert!(map.unregister_with_completion(0x1000, 16).is_none());
        let mut retained = None;
        for generation in 0..256 {
            map.register_with_fault_info(
                0x1000,
                16,
                Box::new([(0, 0)]),
                Box::new([generation]),
                vec![GuestTrapSite {
                    host_offset: 4,
                    guest_rip: generation,
                    access: GuestAccessKind::Read,
                    width: 8,
                }],
                Some(recipe()),
                vec![crate::fault::InstructionFaultInfo::from_ops(
                    generation,
                    Some(generation + 1),
                    &[],
                    crate::CpuMode::Long64,
                )],
            )
            .unwrap();
            assert!(map.unregister_with_completion(0x1000, 15).is_none());
            assert!(map.unregister_with_completion(usize::MAX, 16).is_none());
            assert_eq!(map.lookup_recovery(0x1004).unwrap().0.guest_rip, generation);
            let ticket = map.unregister_with_completion(0x1000, 16).unwrap();
            assert!(ticket.is_complete());
            let stats = map.memory_stats();
            assert_eq!(stats.total(), stats.writer_storage);
            // Warm both alternating vectors before comparing retained capacity.
            if generation == 2 {
                retained = Some(stats.total());
            } else if generation > 2 {
                assert_eq!(Some(stats.total()), retained);
            }
        }
    }

    #[test]
    fn inherited_removal_completion_rejects_before_locking() {
        let map = CodeMap::new();
        map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([7]))
            .unwrap();
        let mut token = map.unregister_with_completion(0x1000, 16).unwrap();
        assert!(token.is_complete());
        token.owner.generation = token.owner.generation.wrapping_sub(1);
        let _locked = map.len.lock().unwrap();
        assert!(!token.is_complete());
    }

    #[test]
    fn retirement_consumption_follows_execution_and_signal_reader_grace() {
        use crate::cache::{CachedBlock, CompiledPtr};
        use crate::code_lifetime::CodeLifetime;
        let domain = Arc::new(CodeLifetime::managed());
        let map = CodeMap::new();
        map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([7]))
            .unwrap();
        let old = unsafe {
            // SAFETY: the fixture retains these extents as opaque identities, never executed.
            domain.register(
                {
                    // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
                    CompiledPtr::new(0x1000 as *const u8)
                },
                16,
            )
        };
        let mut participant = domain.participant();
        let execution = participant.enter();
        let reader = map.read();
        domain.discard(&CachedBlock::Compiled { entry: old.entry() });
        let ticket = domain.retired_units()[0];
        assert!(!domain.execution_complete(ticket));
        drop(execution);
        assert!(domain.execution_complete(ticket));
        let removal = map
            .unregister_with_completion(old.host_start(), old.host_len())
            .unwrap();
        assert!(!removal.is_complete());
        assert_eq!(domain.retired_units().len(), 1);
        assert!(reader.find_entry(0x1000, &mut || ()).is_some());
        drop(reader);
        assert!(removal.is_complete());
        // SAFETY: both grace periods completed; the fixture owns no executable
        // or compiler storage and the removed payload has been collected.
        unsafe { domain.finish_retirement(ticket) };
        assert!(domain.retired_units().is_empty());
        map.register(0x1000, 16, Box::new([(0, 0)]), Box::new([99]))
            .unwrap();
        let new = unsafe {
            // SAFETY: the fixture retains these extents as opaque identities, never executed.
            domain.register(
                {
                    // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
                    CompiledPtr::new(0x1000 as *const u8)
                },
                16,
            )
        };
        let execution = participant.enter();
        assert!(!execution.admits(old.entry()));
        assert!(execution.admits(new.entry()));
        assert_eq!(map.lookup(0x1000), Some(99));
    }

    #[test]
    fn unregister_releases_shared_recipes_and_instruction_descriptors() {
        let map = CodeMap::new();
        for i in 0..2 {
            let rip = 7 + i as u64;
            let descriptor = crate::fault::InstructionFaultInfo::from_ops(
                rip,
                Some(rip + 1),
                &[],
                crate::CpuMode::Long64,
            );
            map.register_with_fault_info(
                0x1000 + i * 32,
                16,
                Box::new([(0, 0)]),
                Box::new([rip]),
                vec![GuestTrapSite {
                    host_offset: 4,
                    guest_rip: rip,
                    access: GuestAccessKind::Read,
                    width: 8,
                }],
                Some(recipe()),
                vec![descriptor],
            )
            .unwrap();
        }
        let recovered = map.lookup_recovery(0x1004).unwrap();
        assert_eq!(
            map.memory_stats().recipes,
            arc_bytes::<FrameRecipe>() as u64
        );
        assert!(map.unregister(0x1000, 16));
        assert_eq!(
            map.memory_stats().recipes,
            arc_bytes::<FrameRecipe>() as u64
        );
        assert!(map.unregister(0x1020, 16));
        let stats = map.memory_stats();
        assert_eq!(stats.recipes + stats.instructions, 0);
        // A result obtained before removal is independent of both pooled objects.
        assert_eq!(recovered.0.guest_rip, 7);
        assert_eq!(recovered.1, recipe());
    }

    #[test]
    fn unregister_balances_tree_restores_capacity_and_preserves_neighbors() {
        fn balanced(n: &Option<Arc<Node>>) -> u8 {
            let Some(n) = n else {
                return 0;
            };
            let left = balanced(&n.left);
            let right = balanced(&n.right);
            assert!(left.abs_diff(right) <= 1);
            assert_eq!(n.height, 1 + left.max(right));
            n.height
        }
        let map = CodeMap::with_capacity(1024);
        for i in 0..1024 {
            map.register(
                0x1000 + i * 32,
                24,
                Box::new([(0, 0)]),
                Box::new([i as u64]),
            )
            .unwrap();
        }
        assert!(!map.unregister(0x1001, 23));
        assert!(!map.unregister(0x1000, 23));
        assert!(!map.unregister(usize::MAX, 24));
        for i in 0..1024 {
            let index = (i * 137) % 1024;
            let pc = 0x1000 + index * 32;
            assert!(map.unregister(pc, 24));
            assert!(!map.unregister(pc, 24));
            assert_eq!(map.lookup(pc), None);
            balanced(&map.len.lock().unwrap().root);
        }
        map.register(0x1000, 24, Box::new([(0, 0)]), Box::new([55]))
            .unwrap();
        assert_eq!(map.lookup(0x1000), Some(55));
    }

    #[test]
    fn compact_metadata_preserves_large_offsets_indices_and_full_width_rips() {
        for max_offset in [255, 256, 65535, 65536, u32::MAX - 1] {
            let rips: Vec<_> = (0..300)
                .map(|i| u64::MAX.wrapping_sub(i * 0x100000000))
                .collect();
            let traps = vec![GuestTrapSite {
                host_offset: max_offset,
                guest_rip: 0x123456789,
                access: GuestAccessKind::ReadWrite,
                width: 64,
            }];
            let metadata = Metadata::new(&[(0, 299), (max_offset, 256)], &rips, &traps);
            assert_eq!(metadata.source(0), Some(rips[299]));
            assert_eq!(metadata.source(max_offset), Some(rips[256]));
            assert_eq!(metadata.trap(max_offset), Some(traps[0]));
            assert_eq!(metadata.trap(max_offset - 1), None);
        }
        // A trap RIP need not appear in the source-location RIP dictionary.
        let metadata = Metadata::new(
            &[],
            &[],
            &[GuestTrapSite {
                host_offset: 0,
                guest_rip: u64::MAX,
                access: GuestAccessKind::Read,
                width: 1,
            }],
        );
        assert_eq!(metadata.trap(0).unwrap().guest_rip, u64::MAX);
    }

    #[test]
    fn metadata_is_bounded_at_one_hundred_thousand_units_and_freed_on_drop() {
        let map = CodeMap::new();
        let mut descriptor =
            crate::fault::InstructionFaultInfo::from_ops(1, Some(2), &[], crate::CpuMode::Long64);
        for i in 0..100_000 {
            let rip = 0x400000 + i as u64 * 16;
            let instructions = (0..3)
                .map(|j| {
                    descriptor.rip = rip + j;
                    descriptor.clone()
                })
                .collect();
            map.register_with_fault_path(
                0x1000 + i * 32,
                24,
                Box::new([(0, 0), (8, 1), (16, 2)]),
                Box::new([rip, rip + 1, rip + 2]),
                vec![GuestTrapSite {
                    host_offset: 4,
                    guest_rip: rip,
                    access: GuestAccessKind::Read,
                    width: 8,
                }],
                Some(recipe()),
                instructions,
                Some(FaultUnit::Block),
            )
            .unwrap();
            if i == 9999 || i == 99999 {
                let stats = map.memory_stats();
                assert!(stats.total() <= 256 * (i as u64 + 1), "{stats:?}");
                assert_eq!(stats.nodes, (i as u64 + 1) * arc_bytes::<Node>() as u64);
                assert_eq!(stats.recipes, arc_bytes::<FrameRecipe>() as u64);
                eprintln!("MEASURED: {} units: {stats:?}", i + 1);
            }
        }
        let accounting = map.accounting.get().unwrap().clone();
        drop(map);
        for counter in [
            &accounting.nodes,
            &accounting.entries,
            &accounting.sources,
            &accounting.traps,
            &accounting.instructions,
        ] {
            assert_eq!(counter.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn trap_lookup_is_exact_and_keeps_split_transfer_records() {
        let map = CodeMap::new();
        let rip = 0x1234_5678_ffff_ffff;
        let sites = vec![
            GuestTrapSite {
                host_offset: 4,
                guest_rip: rip,
                access: GuestAccessKind::Read,
                width: 8,
            },
            GuestTrapSite {
                host_offset: 8,
                guest_rip: rip,
                access: GuestAccessKind::Read,
                width: 8,
            },
            GuestTrapSite {
                host_offset: 16,
                guest_rip: rip + (1 << 32),
                access: GuestAccessKind::ReadWrite,
                width: 4,
            },
        ];
        map.register_with_traps(
            0x1000,
            24,
            Box::new([(0, 0), (12, 1)]),
            Box::new([rip, rip + (1 << 32)]),
            sites.clone(),
        )
        .unwrap();
        // Interrupting the writer must not prevent either lookup from completing.
        let _writer = map.len.lock().unwrap();
        for off in 0..32 {
            let expected = sites
                .iter()
                .find(|s| s.host_offset as usize == off)
                .copied();
            assert_eq!(map.lookup_trap(0x1000 + off), expected);
            if let Some(s) = expected {
                assert_eq!(map.lookup(0x1000 + off), Some(s.guest_rip));
            }
        }
        assert_eq!(map.lookup_trap(0xfff), None);
    }

    #[test]
    fn trap_capacity_exhaustion_preserves_the_published_tree() {
        let mut map = CodeMap::with_capacity(3);
        map.trap_capacity = 1;
        let site = GuestTrapSite {
            host_offset: 4,
            guest_rip: u64::MAX,
            access: GuestAccessKind::Write,
            width: 2,
        };
        map.register_with_traps(
            0x1000,
            8,
            Box::new([(0, 0)]),
            Box::new([u64::MAX]),
            vec![site],
        )
        .unwrap();
        let root = map.root.load(Ordering::Relaxed);
        assert_eq!(
            map.register_with_traps(
                0x2000,
                8,
                Box::new([(0, 0)]),
                Box::new([u64::MAX]),
                vec![site]
            ),
            Err(CodeMapFull)
        );
        assert_eq!(map.root.load(Ordering::Relaxed), root);
        assert_eq!(map.lookup_trap(0x1004), Some(site));
        assert_eq!(map.lookup_trap(0x2004), None);
        let counts = map.len.lock().unwrap();
        assert_eq!(counts.entries, 1);
        assert_eq!(counts.traps, 1);
    }

    #[test]
    fn trap_capacity_discards_spare_allocation() {
        let mut map = CodeMap::with_capacity(2);
        map.trap_capacity = 2;
        let mut traps = Vec::with_capacity(3);
        traps.push(GuestTrapSite {
            host_offset: 0,
            guest_rip: 1,
            access: GuestAccessKind::Read,
            width: 1,
        });
        map.register_with_traps(0x1000, 8, Box::new([]), Box::new([]), traps)
            .unwrap();
        assert_eq!(map.len.lock().unwrap().traps, 1);
        assert_eq!(map.lookup_trap(0x1000).unwrap().guest_rip, 1);
    }

    #[test]
    fn invalid_trap_registration_does_not_poison_writer() {
        let map = CodeMap::new();
        let invalid = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            map.register_with_traps(
                0x1000,
                8,
                Box::new([]),
                Box::new([]),
                vec![GuestTrapSite {
                    host_offset: 8,
                    guest_rip: 1,
                    access: GuestAccessKind::Read,
                    width: 1,
                }],
            )
        }));
        assert!(invalid.is_err());
        assert_eq!(map.register(0x1000, 8, Box::new([]), Box::new([])), Ok(()));
    }

    #[test]
    fn trap_lookup_uses_the_logarithmic_function_index_and_sorted_sites() {
        let map = CodeMap::new();
        for i in 0..2048 {
            let start = 0x1000 + ((i * 137) % 2048) * 4096;
            let sites = (0..256)
                .map(|j| GuestTrapSite {
                    host_offset: j * 4,
                    guest_rip: u64::MAX - i as u64,
                    access: GuestAccessKind::Read,
                    width: 1 << (j % 4),
                })
                .collect();
            map.register_with_traps(
                start,
                2048,
                Box::new([(0, 0)]),
                Box::new([u64::MAX - i as u64]),
                sites,
            )
            .unwrap();
        }
        for i in 0..2048 {
            let start = 0x1000 + ((i * 137) % 2048) * 4096;
            let mut visits = 0;
            assert!(map.read().find_entry(start, &mut || visits += 1).is_some());
            assert!(visits <= 16, "unbalanced index: {visits} visits");
            for j in 0..256 {
                assert_eq!(
                    map.lookup_trap(start + j * 4),
                    Some(GuestTrapSite {
                        host_offset: (j * 4) as u32,
                        guest_rip: u64::MAX - i as u64,
                        access: GuestAccessKind::Read,
                        width: 1 << (j % 4),
                    })
                );
                assert_eq!(map.lookup_trap(start + j * 4 + 1), None);
            }
            assert_eq!(map.lookup_trap(start + 2048), None);
        }
    }

    #[test]
    fn lookup_resolves_within_a_range_and_picks_the_covering_rip() {
        let map = CodeMap::new();
        // Host range [0x1000, 0x1040); two guest instructions at host offsets 0 and 0x10.
        map.register(
            0x1000,
            0x40,
            vec![(0, 0), (0x10, 1)].into_boxed_slice(),
            vec![0x400100, 0x400105].into_boxed_slice(),
        )
        .unwrap();
        assert_eq!(map.lookup(0x1000), Some(0x400100)); // first insn
        assert_eq!(map.lookup(0x100f), Some(0x400100)); // still first insn
        assert_eq!(map.lookup(0x1010), Some(0x400105)); // second insn
        assert_eq!(map.lookup(0x103f), Some(0x400105)); // tail of second insn
        assert_eq!(map.lookup(0x0fff), None); // below the range
        assert_eq!(map.lookup(0x1040), None); // one past the range
    }

    #[test]
    fn lookup_resolves_full_width_rips_by_index() {
        let map = CodeMap::new();
        map.register(
            0x1000,
            0x40,
            vec![(4, 1), (0x10, 0), (0x20, 1)].into_boxed_slice(),
            vec![u64::MAX, 0x1_ffff_ffff].into_boxed_slice(),
        )
        .unwrap();
        assert_eq!(map.lookup(0x1000), None);
        assert_eq!(map.lookup(0x1004), Some(0x1_ffff_ffff));
        assert_eq!(map.lookup(0x100f), Some(0x1_ffff_ffff));
        assert_eq!(map.lookup(0x1010), Some(u64::MAX));
        assert_eq!(map.lookup(0x1020), Some(0x1_ffff_ffff));
        assert_eq!(map.lookup(0x103f), Some(0x1_ffff_ffff));
        assert_eq!(map.lookup(0x1040), None);
    }

    #[test]
    #[should_panic(expected = "CodeMap RIP index out of bounds")]
    fn register_rejects_invalid_rip_indices() {
        CodeMap::new()
            .register(
                0x1000,
                0x40,
                vec![(0, 1)].into_boxed_slice(),
                Box::new([42]),
            )
            .unwrap();
    }

    #[test]
    fn many_entries_resolve() {
        let map = CodeMap::new();
        for i in 0..(1024 + 5) {
            let base = 0x10_0000 + i * 0x10;
            map.register(
                base,
                0x10,
                vec![(0, 0)].into_boxed_slice(),
                vec![(0x40_0000 + i) as u64].into_boxed_slice(),
            )
            .unwrap();
        }
        // Early and late registrations both resolve.
        assert_eq!(map.lookup(0x10_0000), Some(0x40_0000));
        let last = 1024 + 4;
        assert_eq!(
            map.lookup(0x10_0000 + last * 0x10),
            Some((0x40_0000 + last) as u64)
        );
    }
    #[test]
    fn lookup_cost_is_logarithmic() {
        use std::hint::black_box;
        use std::time::Instant;
        let mut costs = Vec::new();
        for n in [128, 8192] {
            let map = CodeMap::new();
            for i in 0..n {
                map.register(0x1000 + i * 16, 8, Box::new([(0, 0)]), Box::new([i as u64]))
                    .unwrap();
            }
            let pc = 0x1000 + (n - 1) * 16;
            let mut visits = 0;
            assert_eq!(map.lookup_probed(pc, || visits += 1), Some((n - 1) as u64));
            let start = Instant::now();
            for _ in 0..20_000 {
                black_box(map.lookup(black_box(pc)));
            }
            eprintln!(
                "MEASURED: {n} functions: {visits} index visits, {:.1} ns/lookup",
                start.elapsed().as_nanos() as f64 / 20_000.0
            );
            costs.push(visits);
        }
        assert!(
            costs[1] <= costs[0] * 4,
            "64x entries must not cost 64x visits: {costs:?}"
        );
    }

    #[test]
    fn capacity_exhaustion_preserves_published_entries() {
        let map = CodeMap::with_capacity(2);
        for i in 0..2 {
            map.register(
                0x1000 + i * 16,
                8,
                Box::new([(0, 0)]),
                Box::new([u64::MAX - i as u64]),
            )
            .unwrap();
        }
        assert_eq!(
            map.register(0x2000, 8, Box::new([(0, 0)]), Box::new([42])),
            Err(CodeMapFull)
        );
        // A handler interrupted while a writer holds the mutex must still resolve.
        let _writer = map.len.lock().unwrap();
        assert_eq!(map.lookup(0x1000), Some(u64::MAX));
        assert_eq!(map.lookup(0x1010), Some(u64::MAX - 1));
        assert_eq!(map.lookup(0x2000), None);
    }

    #[test]
    fn indexed_lookup_matches_linear_reference_in_arbitrary_registration_order() {
        let map = CodeMap::new();
        let mut linear = Vec::new();
        // Odd multiplication permutes this power-of-two range, exercising both
        // insertion directions and all AVL rotation shapes.
        for i in 0..2048 {
            let start = 0x1000 + ((i * 137) % 2048) * 32;
            let rips = [u64::MAX - i as u64, 0x1_0000_0000 + i as u64];
            map.register(start, 24, Box::new([(4, 1), (12, 0)]), Box::new(rips))
                .unwrap();
            linear.push((start, rips));
        }
        for pc in (0x0ffc..0x1000 + 2048 * 32 + 4).step_by(4) {
            let expected = linear
                .iter()
                .find(|(start, _)| pc >= *start && pc < *start + 24)
                .and_then(|(start, rips)| match pc - start {
                    0..4 => None,
                    4..12 => Some(rips[1]),
                    _ => Some(rips[0]),
                });
            assert_eq!(map.lookup(pc), expected, "host PC {pc:#x}");
            let mut visits = 0;
            map.lookup_probed(pc, || visits += 1);
            assert!(visits <= 16, "unbalanced index: {visits} visits");
        }
    }

    #[test]
    fn lookup_during_concurrent_registration_sees_complete_entries() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Barrier;
        let map = CodeMap::new();
        let done = AtomicBool::new(false);
        let barrier = Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                barrier.wait();
                loop {
                    // Read done BEFORE scanning: the final scan must see all ranges.
                    // During earlier scans, even unregistered ranges are probed;
                    // no per-entry handshake can hide an early root publication.
                    let finished = done.load(Ordering::Acquire);
                    for i in 0..2048 {
                        for off in [0, 4, 11, 12, 23, 24, 31] {
                            let expected = match off {
                                4 | 11 => Some(u64::MAX - i as u64),
                                12 | 23 => Some(0x1_0000_0000 + i as u64),
                                _ => None,
                            };
                            let actual = map.lookup(0x1000 + i * 32 + off);
                            if finished || actual.is_some() {
                                assert_eq!(actual, expected, "range {i}, offset {off}");
                            }
                            let trap = map.lookup_trap(0x1000 + i * 32 + off);
                            if finished || trap.is_some() {
                                let expected = (off == 4).then_some(GuestTrapSite {
                                    host_offset: 4,
                                    guest_rip: u64::MAX - i as u64,
                                    access: GuestAccessKind::Read,
                                    width: 8,
                                });
                                assert_eq!(trap, expected);
                            }
                            let recovery = map.lookup_recovery(0x1000 + i * 32 + off);
                            if finished || recovery.is_some() {
                                let expected = (off == 4).then_some((
                                    GuestTrapSite {
                                        host_offset: 4,
                                        guest_rip: u64::MAX - i as u64,
                                        access: GuestAccessKind::Read,
                                        width: 8,
                                    },
                                    recipe(),
                                ));
                                assert_eq!(recovery, expected);
                            }
                        }
                    }
                    if finished {
                        break;
                    }
                }
            });
            barrier.wait();
            for i in 0..2048 {
                map.register_with_recovery(
                    0x1000 + i * 32,
                    24,
                    Box::new([(4, 0), (12, 1)]),
                    Box::new([u64::MAX - i as u64, 0x1_0000_0000 + i as u64]),
                    vec![GuestTrapSite {
                        host_offset: 4,
                        guest_rip: u64::MAX - i as u64,
                        access: GuestAccessKind::Read,
                        width: 8,
                    }],
                    Some(recipe()),
                )
                .unwrap();
            }
            done.store(true, Ordering::Release);
        });
    }
}
