//! Per-vCPU interpreted proof maps indexed by their registered source bytes
//! (xj-to9.45, xj-to9.85; spec.md §17.10), shared by the Flat32/Segmented
//! and paged maps.
use super::*;
use crate::vm::invalidation::{ProofMapVersion, SourceGeneration};
use std::cell::Cell;

/// A proof map's key. `group` names the keys [`ProofMap::remove_group`]
/// drops together; a map whose keys name none keeps no group index.
pub(super) trait ProofKey: Copy + Eq + Hash {
    fn group(&self) -> Option<u64> {
        None
    }
}

impl ProofKey for LegacyBlockKey {}

// Plain integer keys, for the maps the unit tests build.
#[cfg(test)]
impl ProofKey for u64 {}

struct Entry<V> {
    proof: V,
    // Whether a lookup returned it since the last eviction sweep.
    used: Cell<bool>,
    // Its weight (`insert`).
    weight: usize,
    // Its key's slot in `SourceIndex::keys`, which its nodes name.
    slot: u32,
    // Its node in its group's chain, or `NONE` (`ProofKey::group`).
    group: u32,
    // Its first granule node; the others follow through `Node::sibling`.
    spans: u32,
    // Its registered source byte ranges `[lo, hi)`, for diagnostics and coverage assertions.
    #[cfg(any(debug_assertions, feature = "test-hooks"))]
    sources: Box<[(u64, u64)]>,
}

/// A per-vCPU proof map with an index of each proof's registered source
/// bytes (xj-to9.45). A source-generation advance drops only the proofs whose
/// bytes the writes recorded since the map's generation overlap
/// ([`crate::cache::TranslationCache::written_since`]); an unrecorded
/// advance drops every proof, as any advance did before.
// Optimization row: proof map.
pub(super) struct ProofMap<K, V> {
    proofs: EngineMap<K, Entry<V>>,
    generation: SourceGeneration,
    // Advances whenever a proof, and with it its registration, may be
    // dropped or replaced; successor links (`links.rs`) name it.
    version: ProofMapVersion,
    // The sum of the proofs' weights (`insert`).
    weight: usize,
    // Off the proof hit path, out of line.
    index: Box<SourceIndex<K>>,
    // Optimization row: paged proof allocation budget.
    // Clock: none; paged allocation accounting, not cached validity. Spare
    // capacity stays charged after eviction until its allocation is released.
    capacity_weight: Backing,
    // The proof-map census, when it is on (xj-to9.153).
    #[cfg(feature = "test-hooks")]
    census: Option<Box<super::proof_census::MapCensus>>,
}

// A proof holds the bytes its sources registered, and the image it owns
// (`insert_image`), while no source-generation advance since the map's
// generation overlaps them: `reconcile` drops the proofs a recorded write
// overlapped, and every proof at a gap (xj-zw2.5). Its key names the rest.
impl<K, V> crate::vm::invalidation::Assumes for ProofMap<K, V> {
    const ASSUMES: crate::vm::invalidation::ClockSet =
        crate::vm::invalidation::ClockSet::of(&[crate::vm::invalidation::Clock::Source]);
}
pub(in crate::vm) const PROOF_BYTES_ASSUMES: crate::vm::invalidation::ClockSet =
    <ProofMap<(), ()> as crate::vm::invalidation::Assumes>::ASSUMES;

// No node: a chain's end, an empty free list.
const NONE: u32 = u32::MAX;

// The index's granule: 64 bytes (xj-to9.85). A recorded write visits the
// granules it covers and, in each, the proofs whose registered bytes lie
// there, not every proof on its page: a store beside a page of code that
// holds a thousand proofs meets the few whose bytes share its 64.
const GRANULE_BITS: u32 = 6;

// A chain member: one proof's registered bytes within one granule, or a
// proof in its group's chain. Chains are doubly linked through the node
// slab, so a proof leaves each of its chains in constant time. 32 bytes: the
// proof's key is named by its slot.
struct Node {
    // The granule number (address >> GRANULE_BITS) or the group whose
    // chain holds the node.
    chain: u64,
    prev: u32,
    next: u32,
    // The proof's next granule node, `NONE` after its last.
    sibling: u32,
    // The proof's slot in `SourceIndex::keys`.
    slot: u32,
    // A granule node's bytes `[lo, hi)`, as offsets into its granule.
    lo: u8,
    hi: u8,
}

/// The bytes a proof of `key` over `sources` (address, length) adds to the
/// index (xj-to9.85): its key's slot and one node per granule its merged
/// ranges cover, and one for its group. Part of the proof's weight, which
/// `ProofMap::make_room` bounds.
pub(super) fn index_weight<K: ProofKey>(key: &K, sources: &[(u64, u32)]) -> usize {
    let nodes = merged(ranges(sources))
        .map(|(lo, hi)| granules(lo, hi).count())
        .sum::<usize>()
        + usize::from(key.group().is_some());
    nodes * std::mem::size_of::<Node>() + std::mem::size_of::<K>()
}

pub(super) fn allocation_weight(bytes: usize) -> usize {
    allocation_weight_for(
        bytes,
        cfg!(target_os = "macos"),
        crate::memory::host_page_size(),
    )
}

fn allocation_weight_for(bytes: usize, macos: bool, page: usize) -> usize {
    if bytes == 0 {
        0
    } else if macos {
        // macOS nano/tiny/small classes: four bins per doubling, at least
        // 16 bytes, capped at a 16-KiB quantum. Include the usable class at
        // a 16-byte profiling/alignment offset, excluding the offset itself.
        let class = |n: usize| n.next_multiple_of((n.next_power_of_two() / 8).clamp(16, 16384));
        class(bytes).max(class(bytes + 16) - 16)
    } else {
        // glibc malloc/malloc.c, "Chunk representations", request2size,
        // _int_malloc/_int_realloc and sysmalloc_mmap (64-bit chunk layout):
        // https://sourceware.org/git/?p=glibc.git;a=blob;f=malloc/malloc.c;hb=glibc-2.42
        // An arena chunk rounds request + 8 to 16, minimum 32, and exposes
        // chunk - 8 bytes. A reused chunk can retain a 16-byte remainder
        // that is too small to split. Charge that allowance as well.
        let chunk = (bytes + 8).next_multiple_of(16).max(32);
        let arena = chunk - 8 + 16;
        // The default mmap threshold is 128 KiB (applied to chunk size).
        // mmap rounds chunk + 8 to a page and has a full 16-byte header.
        // Keep the arena bound too: glibc can raise its threshold dynamically.
        if chunk >= 128 * 1024 {
            arena.max((chunk + 8).next_multiple_of(page) - 16)
        } else {
            arena
        }
    }
}

pub(super) fn shrink_weight(before: usize, after: usize) -> usize {
    shrink_weight_for(
        before,
        after,
        cfg!(target_os = "macos"),
        crate::memory::host_page_size(),
    )
}

fn shrink_weight_for(before: usize, after: usize, macos: bool, page: usize) -> usize {
    if after == 0 {
        return 0;
    }
    let old = allocation_weight_for(before, macos, page);
    let new = allocation_weight_for(after, macos, page);
    // Model macOS retention above half the original request (including lite's
    // retained boundary case); glibc keeps remainders below its 32-byte chunk.
    if if macos {
        after > before / 2
    } else {
        old.saturating_sub(new) < 32
    } {
        old
    } else {
        new
    }
}

#[derive(Default)]
struct Backing {
    bytes: usize,
    // Growth observations survive deletion/tombstones, which can lower capacity().
    buckets: [usize; 5],
}

// Optimization row: paged proof table shrink.
#[cold]
#[inline(never)]
fn shrink_table<K: Eq + Hash, V>(
    map: &mut EngineMap<K, V>,
    buckets: &mut usize,
    cooldowns: &mut u32,
    table: usize,
) -> bool {
    let shift = table * 4;
    if (*cooldowns >> shift) & 15 != 0 && !map.is_empty() {
        *cooldowns -= 1 << shift;
        return false;
    }
    let target = map.len().saturating_add(map.len() / 4);
    // Use retained buckets: tombstones can lower capacity without freeing storage.
    // Round-down headroom must fit a smaller table, avoiding a same-size rebuild.
    if *buckets <= map.len().saturating_mul(2).max(16) || target > *buckets / 2 - *buckets / 16 {
        return false;
    }
    if map.capacity() > target {
        map.shrink_to(target);
    } else {
        // shrink_to can skip a sparse table whose tombstones hide its backing.
        let mut compact = EngineMap::with_capacity_and_hasher(target, Default::default());
        compact.extend(map.drain());
        *map = compact;
    }
    *buckets = if map.capacity() == 0 {
        0
    } else {
        map.capacity().next_power_of_two().max(4)
    };
    // A sixteenth leaves per sweep: amortize another rebuild over roughly
    // a resident set's worth of evictions, even after tombstone-driven growth.
    *cooldowns = (*cooldowns & !(15 << shift)) | if map.is_empty() { 0 } else { 15 << shift };
    true
}

fn table_weight<K, V>(capacity: usize, buckets: &mut usize) -> usize {
    if capacity != 0 {
        *buckets = (*buckets).max(capacity.next_power_of_two().max(4));
    }
    if *buckets == 0 {
        return 0;
    }
    let group = if cfg!(target_arch = "x86_64") { 16 } else { 8 };
    allocation_weight(*buckets * (std::mem::size_of::<(K, V)>() + 1) + group)
}

// `[start, start + len)` of each source.
fn ranges(sources: &[(u64, u32)]) -> impl Iterator<Item = (u64, u64)> + Clone + '_ {
    sources
        .iter()
        .map(|&(start, len)| (start, start.saturating_add(u64::from(len))))
}

// `ranges` without its empty ones, each run of touching or overlapping
// successive ranges joined into one: the same bytes. A paged lift registers
// one range per instruction, contiguous within a page.
fn merged(ranges: impl Iterator<Item = (u64, u64)>) -> impl Iterator<Item = (u64, u64)> {
    let mut ranges = ranges.filter(|(lo, hi)| lo < hi).peekable();
    std::iter::from_fn(move || {
        let (mut lo, mut hi) = ranges.next()?;
        while let Some(&(a, b)) = ranges.peek() {
            if a > hi || b < lo {
                break;
            }
            (lo, hi) = (lo.min(a), hi.max(b));
            ranges.next();
        }
        Some((lo, hi))
    })
}

// Cold ownership paired with the proof entries, without widening each entry
// or the map that the interpreter probes. Both indices leave with the proof.
// Optimization row: proof image slots.
#[derive(Default)]
struct Images {
    by_ir: EngineMap<usize, u32>,
    by_slot: EngineMap<u32, (usize, Arc<crate::cache::MachineLiftImage>)>,
}

struct SourceIndex<K> {
    images: Option<Box<Images>>,
    // Each granule's chain of the nodes that register its bytes.
    granules: EngineMap<u64, u32>,
    // Each group's chain (`ProofKey::group`).
    groups: EngineMap<u64, u32>,
    nodes: Vec<Node>,
    // The first free node of `nodes`, chained through `next`.
    free: u32,
    // Clock: none; allocation maintenance, not a guest fact. Five four-bit
    // sweep cooldowns fit beside `free`, without widening this allocation.
    shrink_cooldowns: u32,
    // Each held proof's key, by its slot (`Entry::slot`), and the free slots.
    keys: Vec<K>,
    free_keys: Vec<u32>,
    written: Vec<(u64, u64)>,
    // The proofs a recorded write or a group drop names, and the write.
    victims: Vec<(K, (u64, u64))>,
    // Why each dropped proof went, for the relift diagnostics (xj-to9.53).
    #[cfg(feature = "test-hooks")]
    history: EngineMap<K, Dropped>,
    // The largest `weight` since the last `take_peak_weight`.
    #[cfg(feature = "test-hooks")]
    peak: usize,
}

/// Why a proof left the map (`ProofMap::dropped`), with the store that
/// dropped it and its registered source bytes.
#[cfg(feature = "test-hooks")]
pub(super) struct Dropped {
    pub(super) cause: super::diag::ReliftCause,
    pub(super) write: Option<(u64, u64)>,
    pub(super) sources: Box<[(u64, u64)]>,
}

/// The cause a proof map records for a drop: a `diag::ReliftCause` with
/// `test-hooks`, nothing otherwise (`why!`).
#[cfg(feature = "test-hooks")]
pub(super) type Why = super::diag::ReliftCause;
#[cfg(not(feature = "test-hooks"))]
pub(super) type Why = ();

// Keys whose drop the diagnostics remember per map.
#[cfg(feature = "test-hooks")]
const HISTORY: usize = 1 << 16;

impl<K, V> Default for ProofMap<K, V> {
    fn default() -> Self {
        Self {
            proofs: EngineMap::default(),
            generation: SourceGeneration::ZERO,
            version: ProofMapVersion::ZERO,
            weight: 0,
            capacity_weight: Backing::default(),
            index: Box::new(SourceIndex {
                images: None,
                granules: EngineMap::default(),
                groups: EngineMap::default(),
                nodes: Vec::new(),
                free: NONE,
                keys: Vec::new(),
                free_keys: Vec::new(),
                written: Vec::new(),
                victims: Vec::new(),
                shrink_cooldowns: 0,
                #[cfg(feature = "test-hooks")]
                history: EngineMap::default(),
                #[cfg(feature = "test-hooks")]
                peak: 0,
            }),
            #[cfg(feature = "test-hooks")]
            census: None,
        }
    }
}

// The granules `[lo, hi)` covers, each with the offsets of its bytes there.
fn granules(lo: u64, hi: u64) -> impl Iterator<Item = (u64, u8, u8)> {
    let (first, last) = if lo < hi {
        (lo >> GRANULE_BITS, (hi - 1) >> GRANULE_BITS)
    } else {
        (1, 0)
    };
    (first..=last).map(move |granule| {
        let base = granule << GRANULE_BITS;
        let end = base.saturating_add(1 << GRANULE_BITS);
        (
            granule,
            (lo.max(base) - base) as u8,
            (hi.min(end) - base) as u8,
        )
    })
}

impl<K: ProofKey> SourceIndex<K> {
    fn chains(&mut self, group: bool) -> &mut EngineMap<u64, u32> {
        if group {
            &mut self.groups
        } else {
            &mut self.granules
        }
    }

    // A new node at the head of `chain`'s chain.
    fn add(&mut self, slot: u32, chain: u64, (lo, hi): (u8, u8), sibling: u32, group: bool) -> u32 {
        let next = self.chains(group).get(&chain).copied().unwrap_or(NONE);
        let node = Node {
            chain,
            prev: NONE,
            next,
            sibling,
            slot,
            lo,
            hi,
        };
        let n = if self.free == NONE {
            let n = u32::try_from(self.nodes.len()).expect("proof index nodes");
            assert_ne!(n, NONE, "proof index nodes");
            self.nodes.push(node);
            n
        } else {
            let n = self.free;
            self.free = self.nodes[n as usize].next;
            self.nodes[n as usize] = node;
            n
        };
        if next != NONE {
            self.nodes[next as usize].prev = n;
        }
        self.chains(group).insert(chain, n);
        n
    }

    // Unlink node `n` from its chain and free it.
    fn unlink(&mut self, n: u32, group: bool) {
        let Node {
            chain, prev, next, ..
        } = self.nodes[n as usize];
        if prev == NONE {
            if next == NONE {
                self.chains(group).remove(&chain);
            } else {
                self.chains(group).insert(chain, next);
            }
        } else {
            self.nodes[prev as usize].next = next;
        }
        if next != NONE {
            self.nodes[next as usize].prev = prev;
        }
        self.nodes[n as usize].next = self.free;
        self.free = n;
    }

    // Register a proof of `key` over `sources`: its key's slot, its group
    // node and its granule nodes, one per granule of each merged range
    // (`merged`). An empty range registers no byte.
    fn register(&mut self, key: K, sources: impl Iterator<Item = (u64, u64)>) -> (u32, u32, u32) {
        let slot = if let Some(slot) = self.free_keys.pop() {
            self.keys[slot as usize] = key;
            slot
        } else {
            let slot = u32::try_from(self.keys.len()).expect("proof index slots");
            self.keys.push(key);
            slot
        };
        let group = key
            .group()
            .map_or(NONE, |group| self.add(slot, group, (0, 0), NONE, true));
        let mut spans = NONE;
        for (lo, hi) in merged(sources) {
            for (granule, lo, hi) in granules(lo, hi) {
                spans = self.add(slot, granule, (lo, hi), spans, false);
            }
        }
        (slot, group, spans)
    }

    // Unlink every node of a proof `register` returned and free its slot.
    fn release(&mut self, slot: u32, group: u32, spans: u32) {
        self.free_keys.push(slot);
        if group != NONE {
            self.unlink(group, true);
        }
        let mut n = spans;
        while n != NONE {
            let sibling = self.nodes[n as usize].sibling;
            self.unlink(n, false);
            n = sibling;
        }
    }

    fn clear(&mut self) {
        self.shrink_cooldowns = 0;
        self.granules.clear();
        self.groups.clear();
        self.nodes.clear();
        self.free = NONE;
        self.keys.clear();
        self.free_keys.clear();
    }

    // Append to `victims` each proof whose registered bytes a write of
    // `written` overlaps, with the write, in the order of `written`.
    fn overlapping(&self, written: &[(u64, u64)], victims: &mut Vec<(K, (u64, u64))>) {
        for &(lo, hi) in written {
            for (granule, a, b) in granules(lo, hi) {
                let mut n = self.granules.get(&granule).copied().unwrap_or(NONE);
                while n != NONE {
                    let node = &self.nodes[n as usize];
                    if node.lo < b && a < node.hi {
                        victims.push((self.keys[node.slot as usize], (lo, hi)));
                    }
                    n = node.next;
                }
            }
        }
    }
}

impl<K: ProofKey, V> ProofMap<K, V> {
    /// Name, len, capacity, buckets, entry bytes, requested bytes and charge.
    #[cfg(any(test, feature = "test-hooks"))]
    pub(super) fn backing_layout(&self) -> Vec<(&'static str, [usize; 6])> {
        fn table<K, V>(
            name: &'static str,
            map: &EngineMap<K, V>,
            buckets: usize,
        ) -> (&'static str, [usize; 6]) {
            let buckets = buckets.max(if map.capacity() == 0 {
                0
            } else {
                map.capacity().next_power_of_two().max(4)
            });
            let entry = std::mem::size_of::<(K, V)>();
            let requested = if buckets == 0 {
                0
            } else {
                buckets * (entry + 1) + if cfg!(target_arch = "x86_64") { 16 } else { 8 }
            };
            (
                name,
                [
                    map.len(),
                    map.capacity(),
                    buckets,
                    entry,
                    requested,
                    allocation_weight(requested),
                ],
            )
        }
        fn slab<T>(name: &'static str, values: &Vec<T>) -> (&'static str, [usize; 6]) {
            let entry = std::mem::size_of::<T>();
            let requested = values.capacity() * entry;
            (
                name,
                [
                    values.len(),
                    values.capacity(),
                    0,
                    entry,
                    requested,
                    allocation_weight(requested),
                ],
            )
        }
        let i = &self.index;
        let b = &self.capacity_weight.buckets;
        let mut rows = vec![
            table("proofs", &self.proofs, b[0]),
            table("granules", &i.granules, b[1]),
            table("groups", &i.groups, b[2]),
            slab("nodes", &i.nodes),
            slab("keys", &i.keys),
            slab("free_keys", &i.free_keys),
        ];
        if let Some(images) = &i.images {
            rows.push(table("images_by_ir", &images.by_ir, b[3]));
            rows.push(table("images_by_slot", &images.by_slot, b[4]));
        }
        rows
    }

    fn paged_capacity(&mut self) -> usize {
        let i = &self.index;
        let b = &mut self.capacity_weight.buckets;
        allocation_weight(std::mem::size_of::<SourceIndex<K>>())
            + table_weight::<K, Entry<V>>(self.proofs.capacity(), &mut b[0])
            + allocation_weight(i.nodes.capacity() * std::mem::size_of::<Node>())
            + allocation_weight(i.keys.capacity() * std::mem::size_of::<K>())
            + allocation_weight(i.free_keys.capacity() * 4)
            + table_weight::<u64, u32>(i.granules.capacity(), &mut b[1])
            + table_weight::<u64, u32>(i.groups.capacity(), &mut b[2])
            + if let Some(images) = &i.images {
                allocation_weight(std::mem::size_of::<Images>())
                    + table_weight::<usize, u32>(images.by_ir.capacity(), &mut b[3])
                    + table_weight::<u32, (usize, Arc<crate::cache::MachineLiftImage>)>(
                        images.by_slot.capacity(),
                        &mut b[4],
                    )
            } else {
                b[3..].fill(0);
                0
            }
    }

    #[cold]
    #[inline(never)]
    fn shrink_paged_tables(&mut self) {
        if self.capacity_weight.bytes == 0 {
            return;
        }
        let b = &mut self.capacity_weight.buckets;
        let i = &mut self.index;
        let cooldowns = &mut i.shrink_cooldowns;
        let mut shrunk = shrink_table(&mut self.proofs, &mut b[0], cooldowns, 0);
        shrunk |= shrink_table(&mut i.granules, &mut b[1], cooldowns, 1);
        shrunk |= shrink_table(&mut i.groups, &mut b[2], cooldowns, 2);
        if let Some(images) = &mut i.images {
            shrunk |= shrink_table(&mut images.by_ir, &mut b[3], cooldowns, 3);
            shrunk |= shrink_table(&mut images.by_slot, &mut b[4], cooldowns, 4);
        }
        if shrunk {
            let capacity = self.paged_capacity();
            self.weight = self.weight - self.capacity_weight.bytes + capacity;
            self.capacity_weight.bytes = capacity;
        }
    }

    fn release_paged_capacity(&mut self) {
        self.clear(why!(Bound));
        self.proofs = EngineMap::default();
        let i = &mut self.index;
        i.granules = EngineMap::default();
        i.groups = EngineMap::default();
        i.nodes = Vec::new();
        i.keys = Vec::new();
        i.free_keys = Vec::new();
        i.written = Vec::new();
        i.victims = Vec::new();
        self.capacity_weight = Backing::default();
        self.capacity_weight.bytes = self.paged_capacity();
        self.weight = self.capacity_weight.bytes;
    }

    /// Reserve before eviction so spare backing remains in the byte budget.
    /// A reduced budget can require releasing backing as well as proofs.
    pub(super) fn prepare_paged(
        &mut self,
        key: &K,
        sources: &[(u64, u32)],
        image: bool,
        incoming: usize,
        budget: usize,
    ) -> bool {
        if self.proofs.contains_key(key) {
            self.remove_because(key, why!(First), None);
        }
        if incoming > budget {
            if self.capacity_weight.bytes > budget {
                self.release_paged_capacity();
            }
            self.make_room_paged(usize::MAX, budget, 0, why!(Bound), |_| false);
            return false;
        }
        let nodes =
            (index_weight(key, sources) - std::mem::size_of::<K>()) / std::mem::size_of::<Node>();
        for _ in 0..2 {
            self.proofs.reserve(1);
            let i = &mut self.index;
            i.nodes.reserve(nodes);
            let keys = usize::from(i.free_keys.is_empty());
            i.keys.reserve(keys);
            i.free_keys.reserve(i.keys.len() + keys - i.free_keys.len());
            i.granules.reserve(nodes);
            i.groups.reserve(usize::from(key.group().is_some()));
            if image {
                let images = i.images.get_or_insert_with(Box::default);
                images.by_ir.reserve(1);
                images.by_slot.reserve(1);
            }
            let capacity = self.paged_capacity();
            self.weight = self.weight - self.capacity_weight.bytes + capacity;
            self.capacity_weight.bytes = capacity;
            if capacity + incoming <= budget {
                return true;
            }
            self.release_paged_capacity();
        }
        false
    }

    #[inline(always)]
    pub(super) fn get(&self, key: &K) -> Option<&V> {
        self.proofs.get(key).map(|entry| {
            #[cfg(any(test, feature = "test-hooks"))]
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::ProofBytes);
            entry.used.set(true);
            &entry.proof
        })
    }

    #[cfg(debug_assertions)]
    pub(super) fn assert_code_covered(&self, key: &K, memory: &crate::Memory) {
        for &(lo, hi) in &self.proofs[key].sources {
            memory.assert_code_covered(lo, hi);
        }
    }

    /// A resolver's lookup: `get`, counted by the proof-map census.
    #[inline(always)]
    pub(super) fn lookup(&self, key: &K) -> Option<&V> {
        let found = self.get(key);
        #[cfg(feature = "test-hooks")]
        if let Some(census) = &self.census {
            let count = if found.is_some() {
                &census.hits
            } else {
                &census.misses
            };
            count.set(count.get() + 1);
        }
        found
    }

    /// A resolver's first lookup, whose miss looks again in the cold
    /// resolve (`lookup`): `get`, its hit counted by the proof-map census.
    #[inline(always)]
    pub(super) fn lookup_hit(&self, key: &K) -> Option<&V> {
        let found = self.get(key);
        #[cfg(feature = "test-hooks")]
        if let (Some(census), Some(_)) = (&self.census, found) {
            census.hits.set(census.hits.get() + 1);
        }
        found
    }

    /// Test-only: start the proof-map census of this map.
    #[cfg(feature = "test-hooks")]
    pub(super) fn enable_census(&mut self) {
        self.census.get_or_insert_with(Box::default);
    }

    /// Test-only: move this map's census out, so a replacement map can keep
    /// counting where this one stopped (`adopt_census`).
    #[cfg(feature = "test-hooks")]
    pub(super) fn take_census_state(&mut self) -> Option<Box<super::proof_census::MapCensus>> {
        self.census.take()
    }

    /// Test-only: continue a census moved out by `take_census_state`.
    #[cfg(feature = "test-hooks")]
    pub(super) fn adopt_census(&mut self, census: Option<Box<super::proof_census::MapCensus>>) {
        if census.is_some() {
            self.census = census;
        }
    }

    /// Test-only: the proof-map census of this map under `bound` and
    /// `budget`, if it is on; `take` restarts its counts.
    #[cfg(feature = "test-hooks")]
    pub(super) fn census(
        &self,
        bound: usize,
        budget: usize,
    ) -> Option<super::proof_census::ProofMapStats> {
        let shape = [self.len(), self.weight, self.index_bytes(), bound, budget];
        Some(self.census.as_deref()?.snapshot(shape))
    }

    #[cfg(feature = "test-hooks")]
    pub(super) fn take_census(
        &mut self,
        bound: usize,
        budget: usize,
    ) -> Option<super::proof_census::ProofMapStats> {
        let shape = [self.len(), self.weight, self.index_bytes(), bound, budget];
        Some(self.census.as_deref_mut()?.read(true, shape))
    }

    pub(super) fn contains_key(&self, key: &K) -> bool {
        self.proofs.contains_key(key)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub(super) fn len(&self) -> usize {
        self.proofs.len()
    }

    /// The proof generation the map last reconciled to: its proofs hold
    /// every byte as of it (decision-27 §2.4).
    pub(super) fn generation(&self) -> SourceGeneration {
        self.generation
    }

    pub(super) fn version(&self) -> ProofMapVersion {
        self.version
    }

    /// The proof-map clock's invalidation entry point (xj-zw2.5,
    /// `vm::invalidation`): every event has an arm, and only the arms of
    /// events whose clocks include `Clock::ProofMap` advance the version,
    /// which debug builds check. Its other advances are per proof, where a
    /// proof is dropped or replaced (`remove_because`, written bytes at
    /// `reconcile`), or the map's owner drops every proof for its event
    /// (`clear`, `reset`: a mapping change, a restore). With a constant
    /// event `on` folds to the one add of its arm.
    #[inline(always)]
    pub(super) fn on(&mut self, event: crate::vm::invalidation::Event) {
        use crate::vm::invalidation::Event;
        let before = self.version;
        match event {
            // One proof leaves to keep the map within its bound (`evict`).
            Event::ProofEviction => self.version = self.version.next(),
            // Bytes: `reconcile` drops the proofs the writes overlap, each
            // advancing the version.
            Event::CodeStore
            | Event::HostWrite
            | Event::LivePatch
            | Event::Promotion
            | Event::Demotion => {}
            // The owner's: `clear` or `reset` (`paging::State::invalidate`,
            // `reconcile`'s mapping identity; a translation flush replaces
            // the unpaged map).
            Event::Map | Event::Unmap | Event::Restore | Event::Cr3Load => {}
            // Keys and pages name these; a proof keeps its registration.
            Event::Invlpg { .. }
            | Event::PagingControl
            | Event::Selection
            | Event::A20
            | Event::RunBoundary => {}
            Event::UnitPublish | Event::UnitSuspend | Event::UnitRevive | Event::UnitRetire => {}
        }
        debug_assert!(
            crate::vm::invalidation::clocks(event).has(crate::vm::invalidation::Clock::ProofMap)
                || self.version == before,
            "{event:?} advanced the proof-map clock its table entry omits"
        );
    }

    /// The sum of the proofs' weights.
    #[cfg(any(test, feature = "test-hooks"))]
    pub(super) fn weight(&self) -> usize {
        self.weight
    }

    /// The bytes the index holds now: its node and key slabs and its chain
    /// heads, at their capacity. Diagnostics only.
    #[cfg(feature = "test-hooks")]
    pub(super) fn index_bytes(&self) -> usize {
        let index = &self.index;
        let head = std::mem::size_of::<(u64, u32)>() + 1;
        index.nodes.capacity() * std::mem::size_of::<Node>()
            + index.keys.capacity() * std::mem::size_of::<K>()
            + index.free_keys.capacity() * 4
            + (index.granules.capacity() + index.groups.capacity()) * head
    }

    #[cfg(feature = "test-hooks")]
    pub(super) fn index_allocations(&self) -> Vec<usize> {
        let i = &self.index;
        let mut pointers = vec![&**i as *const SourceIndex<K> as usize];
        if i.nodes.capacity() != 0 {
            pointers.push(i.nodes.as_ptr() as usize);
        }
        if i.keys.capacity() != 0 {
            pointers.push(i.keys.as_ptr() as usize);
        }
        if i.free_keys.capacity() != 0 {
            pointers.push(i.free_keys.as_ptr() as usize);
        }
        if let Some((key, _)) = i.granules.iter().next() {
            pointers.push(key as *const u64 as usize);
        }
        if let Some((key, _)) = i.groups.iter().next() {
            pointers.push(key as *const u64 as usize);
        }
        if i.written.capacity() != 0 {
            pointers.push(i.written.as_ptr() as usize);
        }
        if i.victims.capacity() != 0 {
            pointers.push(i.victims.as_ptr() as usize);
        }
        pointers
    }

    /// The largest sum of weights since the last call. Diagnostics only.
    #[cfg(feature = "test-hooks")]
    pub(super) fn take_peak_weight(&mut self) -> usize {
        std::mem::replace(&mut self.index.peak, self.weight)
    }

    pub(super) fn clear(&mut self, _why: Why) {
        self.version = self.version.next();
        #[cfg(feature = "test-hooks")]
        for (key, entry) in self.proofs.drain() {
            if let Some(census) = &mut self.census {
                census.removed(&key, _why);
            }
            self.index.remember(key, _why, None, entry.sources);
        }
        self.proofs.clear();
        self.index.images = None;
        self.index.clear();
        if self.capacity_weight.bytes != 0 {
            self.capacity_weight.bytes = self.paged_capacity();
        }
        self.weight = self.capacity_weight.bytes;
    }

    /// Drop every proof; later advances are compared from `generation`.
    pub(super) fn reset(&mut self, generation: SourceGeneration, why: Why) {
        self.clear(why);
        self.generation = generation;
    }

    /// Drop the proof for `key`, if any, after a lift that could not be
    /// published: its next lift is counted as `Unpublished`.
    pub(super) fn remove_unpublished(&mut self, key: &K) {
        self.remove_because(key, why!(Unpublished), None);
        // A key with no proof still names why it lifts again.
        #[cfg(feature = "test-hooks")]
        if let Some(entry) = self.index.history.get_mut(key) {
            entry.cause = why!(Unpublished);
        } else {
            self.index
                .remember(*key, why!(Unpublished), None, Box::default());
        }
    }

    /// Drop every proof whose key names `group` (`ProofKey::group`),
    /// recording why: a walk of the group's chain, not of every proof.
    pub(super) fn remove_group(&mut self, group: u64, why: Why) {
        let mut victims = std::mem::take(&mut self.index.victims);
        let mut n = self.index.groups.get(&group).copied().unwrap_or(NONE);
        while n != NONE {
            let node = &self.index.nodes[n as usize];
            victims.push((self.index.keys[node.slot as usize], (0, 0)));
            n = node.next;
        }
        for (key, _) in &victims {
            self.remove_because(key, why, None);
        }
        victims.clear();
        self.index.victims = victims;
    }

    /// Test-only (the churn census): whether a proof's registered bytes
    /// overlap `[lo, hi)`.
    #[cfg(feature = "test-hooks")]
    pub(super) fn overlaps(&mut self, lo: u64, hi: u64) -> bool {
        let mut victims = std::mem::take(&mut self.index.victims);
        self.index.overlapping(&[(lo, hi)], &mut victims);
        let hit = !victims.is_empty();
        victims.clear();
        self.index.victims = victims;
        hit
    }

    /// Drop the proof for `key`, if any, recording why.
    pub(super) fn remove(&mut self, key: &K, why: Why) {
        self.remove_because(key, why, None);
    }

    fn remove_because(&mut self, key: &K, _why: Why, _write: Option<(u64, u64)>) {
        self.version = self.version.next();
        let Some(entry) = self.proofs.remove(key) else {
            return;
        };
        self.release_entry(*key, entry, _why, _write);
    }

    fn release_entry(&mut self, _key: K, entry: Entry<V>, _why: Why, _write: Option<(u64, u64)>) {
        if let Some(images) = &mut self.index.images {
            if let Some((id, _)) = images.by_slot.remove(&entry.slot) {
                images.by_ir.remove(&id);
            }
        }
        self.weight -= entry.weight;
        self.index.release(entry.slot, entry.group, entry.spans);
        #[cfg(feature = "test-hooks")]
        if let Some(census) = &mut self.census {
            census.removed(&_key, _why);
        }
        #[cfg(feature = "test-hooks")]
        self.index.remember(_key, _why, _write, entry.sources);
    }

    /// Why the proof for `key` was last dropped; `None` for a key this map
    /// never held (or has forgotten). Relift diagnostics only.
    #[cfg(feature = "test-hooks")]
    pub(super) fn dropped(&self, key: &K) -> Option<&Dropped> {
        self.index.history.get(key)
    }

    /// Insert a proof registered over `sources` (address, length) that
    /// weighs `weight` (its IR bytes and `index_weight`, `make_room`'s
    /// budget).
    #[cfg(test)]
    pub(super) fn insert(&mut self, key: K, proof: V, sources: &[(u64, u32)], weight: usize) {
        self.insert_image(key, proof, sources, weight, None);
    }

    pub(super) fn image(&self, ir: &Arc<IrBlock>) -> Option<Arc<crate::cache::MachineLiftImage>> {
        let images = self.index.images.as_ref()?;
        let slot = images.by_ir.get(&(Arc::as_ptr(ir) as usize))?;
        let (_, image) = images.by_slot.get(slot)?;
        image.reconcile(self.generation);
        Some(image.clone())
    }

    #[inline(never)]
    pub(super) fn insert_image(
        &mut self,
        key: K,
        proof: V,
        sources: &[(u64, u32)],
        weight: usize,
        image: Option<(usize, Arc<crate::cache::MachineLiftImage>)>,
    ) {
        if self.proofs.contains_key(&key) {
            self.remove_because(&key, why!(First), None);
        }
        let ranges = ranges(sources);
        #[cfg(feature = "test-hooks")]
        self.index.history.remove(&key);
        let (slot, group, spans) = self.index.register(key, ranges.clone());
        if let Some((id, image)) = image {
            let images = self.index.images.get_or_insert_with(Box::default);
            images.by_ir.insert(id, slot);
            images.by_slot.insert(slot, (id, image));
        }
        self.proofs.insert(
            key,
            Entry {
                proof,
                used: Cell::new(false),
                weight,
                slot,
                group,
                spans,
                #[cfg(any(debug_assertions, feature = "test-hooks"))]
                sources: ranges.collect(),
            },
        );
        self.weight += weight;
        #[cfg(feature = "test-hooks")]
        {
            self.index.peak = self.index.peak.max(self.weight);
        }
    }

    #[cfg(test)]
    pub(super) fn keys(&self) -> impl Iterator<Item = &K> {
        self.proofs.keys()
    }

    #[cfg(test)]
    pub(super) fn values(&self) -> impl Iterator<Item = &V> {
        self.proofs.values().map(|entry| &entry.proof)
    }

    #[cfg(feature = "test-hooks")]
    pub(super) fn storage(&self) -> impl Iterator<Item = (&V, usize, usize, usize, usize)> {
        self.proofs.iter().enumerate().map(|(n, (_, entry))| {
            let image = self
                .index
                .images
                .as_ref()
                .and_then(|i| i.by_slot.get(&entry.slot));
            (
                &entry.proof,
                entry.weight
                    + self.capacity_weight.bytes / self.proofs.len()
                    + usize::from(n < self.capacity_weight.bytes % self.proofs.len()),
                image.map_or(0, |(_, i)| i.weight()),
                std::mem::size_of_val(&*entry.sources),
                entry.weight,
            )
        })
    }

    #[cfg(feature = "test-hooks")]
    pub(super) fn stored_image(&self, ir: usize) -> Option<&crate::cache::MachineLiftImage> {
        let images = self.index.images.as_ref()?;
        let slot = images.by_ir.get(&ir)?;
        Some(&images.by_slot.get(slot)?.1)
    }

    #[cfg(test)]
    pub(super) fn entries(&self) -> impl Iterator<Item = (&K, &V)> {
        self.proofs.iter().map(|(key, entry)| (key, &entry.proof))
    }

    /// Make room for one more proof, of weight `incoming`, in a map of at
    /// most `bound` proofs weighing at most `budget` in all: once either is
    /// reached, drop proofs until both are three quarters or less, rather
    /// than all (xj-to9.53, xj-to9.56), by second chance: first the proofs
    /// no lookup returned since the last sweep and that `hot` (a successor
    /// link or a running walk holding the block) does not name, then,
    /// every flag cleared, the rest in map order. A hot loop under pressure
    /// from blocks entered once (an interrupt path through many contexts)
    /// keeps its proofs. Among equally cold proofs the order is the map's
    /// bucket order, which the fixed hasher makes the same keys every time
    /// rather than the oldest: a loop over more blocks than the bound keeps
    /// a stable three quarters proved, where evicting by age would evict
    /// each block just before its reuse. Returns whether it swept. A sweep
    /// visits every proof and drops a quarter of the bound or the budget,
    /// each in time proportional to its registration: a constant cost per
    /// insert, amortized.
    #[inline(never)]
    pub(super) fn make_room(
        &mut self,
        bound: usize,
        budget: usize,
        incoming: usize,
        why: Why,
        hot: impl Fn(&V) -> bool,
    ) -> bool {
        if self.proofs.len() < bound && self.weight + incoming <= budget {
            return false;
        }
        let (count, weight) = (bound - bound / 4, budget - budget / 4);
        let (mut left, mut heavy) = (self.proofs.len(), self.weight + incoming);
        // One pass: cold proofs in map order until both targets are met,
        // and the others in map order for when too few are cold.
        let mut gone: Vec<K> = Vec::new();
        let mut rest: Vec<(K, usize)> = Vec::new();
        #[cfg(feature = "test-hooks")]
        let visited = self.proofs.len();
        for (key, entry) in &self.proofs {
            if (left > count || heavy > weight) && !entry.used.get() && !hot(&entry.proof) {
                gone.push(*key);
                left -= 1;
                heavy -= entry.weight;
            } else {
                rest.push((*key, entry.weight));
            }
            entry.used.set(false);
        }
        #[cfg(feature = "test-hooks")]
        let cold = gone.len();
        for (key, w) in rest {
            if left <= count && heavy <= weight {
                break;
            }
            gone.push(key);
            left -= 1;
            heavy -= w;
        }
        #[cfg(feature = "test-hooks")]
        if let Some(census) = &mut self.census {
            let stats = &mut census.stats;
            stats.sweeps += 1;
            stats.visited += visited as u64;
            stats.swept += gone.len() as u64;
            stats.swept_hot += (gone.len() - cold) as u64;
        }
        for key in gone {
            self.remove_because(&key, why, None);
        }
        true
    }

    /// Sample victims without replacement in the map's own storage. A changing
    /// per-map seed spreads losses across cyclic working sets. Used and linked
    /// proofs survive when cold proofs can meet both sweep targets.
    /// A sixteenth is removed per sweep: the bounded number of full traversals
    /// costs constant work per eviction, amortized, without a key buffer.
    #[inline(always)]
    pub(super) fn make_room_paged(
        &mut self,
        bound: usize,
        budget: usize,
        incoming: usize,
        why: Why,
        hot: impl Fn(&V) -> bool,
    ) -> bool {
        if self.proofs.len() < bound && self.weight + incoming <= budget {
            return false;
        }
        let swept = self.evict(bound, budget, incoming, why, hot);
        self.shrink_paged_tables();
        swept
    }

    #[cold]
    #[inline(never)]
    fn evict(
        &mut self,
        bound: usize,
        budget: usize,
        incoming: usize,
        why: Why,
        hot: impl Fn(&V) -> bool,
    ) -> bool {
        let count = (bound - bound / 16).min(bound.saturating_sub(usize::from(incoming != 0)));
        let target = (budget - budget / 16).max(incoming + self.capacity_weight.bytes);
        let average =
            ((self.weight - self.capacity_weight.bytes) / self.proofs.len().max(1)).max(1);
        let (mut left, mut heavy) = (self.proofs.len(), self.weight + incoming);
        let mut proofs = std::mem::take(&mut self.proofs);
        // The existing version counter changes on eviction; mixing it gives
        // each sweep a new seed without widening the cache's cold storage.
        let mut random = crate::cache::cache_hash::dispatch_hash(self.version.get());
        let mut cold = 0;
        let mut cold_weight = 0;
        // A compiler can release its IR while the sweep runs. Snapshot hotness
        // once so candidate counting and selection see the same membership.
        for entry in proofs.values() {
            let protected = entry.used.get() || hot(&entry.proof);
            entry.used.set(protected);
            cold += usize::from(!protected);
            if !protected {
                cold_weight += entry.weight;
            }
        }
        #[cfg(debug_assertions)]
        {
            // One audit traversal per sweep; the eviction loop checks the
            // maintained totals against release_entry's incremental accounting.
            let (mut counted_cold, mut counted_cold_weight, mut total) =
                (0, 0, self.capacity_weight.bytes);
            for entry in proofs.values() {
                total += entry.weight;
                if !entry.used.get() {
                    counted_cold += 1;
                    counted_cold_weight += entry.weight;
                }
            }
            debug_assert_eq!(cold, counted_cold);
            debug_assert_eq!(cold_weight, counted_cold_weight);
            debug_assert_eq!(total, self.weight, "pinned IR stays in the eviction weight");
        }
        #[cfg(feature = "test-hooks")]
        let mut sweep = [proofs.len() as u64, 0, 0];
        for fallback in [false, true] {
            #[cfg(feature = "test-hooks")]
            {
                sweep[0] += proofs.len() as u64;
            }
            let mut eligible = if fallback { proofs.len() } else { cold };
            let mut available = if fallback {
                self.weight - self.capacity_weight.bytes
            } else {
                cold_weight
            };
            for (key, entry) in proofs.extract_if(|_, entry| {
                if left <= count && heavy <= target {
                    return false;
                }
                if !fallback && entry.used.get() {
                    return false;
                }
                let needed = left
                    .saturating_sub(count)
                    .max(heavy.saturating_sub(target).div_ceil(average))
                    .min(eligible);
                random = random.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let draw = ((u128::from(crate::cache::cache_hash::dispatch_hash(random))
                    * eligible as u128)
                    >> 64) as usize;
                eligible -= 1;
                available -= entry.weight;
                // Do not skip a weight the remaining candidates cannot replace.
                // The average chooses a sample size, not whether cold proofs suffice.
                let required = heavy.saturating_sub(target) > available;
                if required || draw < needed {
                    left -= 1;
                    heavy -= entry.weight;
                    true
                } else {
                    false
                }
            }) {
                #[cfg(feature = "test-hooks")]
                {
                    sweep[1] += 1;
                    sweep[2] += u64::from(fallback);
                }
                self.on(crate::vm::invalidation::Event::ProofEviction);
                self.release_entry(key, entry, why, None);
            }
            debug_assert_eq!(left, proofs.len(), "pinned and cold proofs counted once");
            debug_assert_eq!(heavy, incoming + self.weight);
            if left <= count && heavy <= target {
                break;
            }
        }
        for entry in proofs.values() {
            entry.used.set(false);
        }
        #[cfg(feature = "test-hooks")]
        if let Some(census) = &mut self.census {
            let stats = &mut census.stats;
            stats.sweeps += 1;
            stats.visited += sweep[0];
            stats.swept += sweep[1];
            stats.swept_hot += sweep[2];
        }
        self.proofs = proofs;
        debug_assert!(self.weight + incoming <= budget);
        true
    }

    /// Drop the proofs that source writes since the map's generation
    /// overlapped, and return the current source generation.
    #[inline(always)]
    pub(super) fn reconcile(&mut self, cache: &crate::cache::TranslationCache) -> SourceGeneration {
        let generation = cache.proof_generation();
        if generation == self.generation {
            return generation;
        }
        self.drop_written(cache)
    }

    #[cold]
    #[inline(never)]
    fn drop_written(&mut self, cache: &crate::cache::TranslationCache) -> SourceGeneration {
        let mut written = std::mem::take(&mut self.index.written);
        #[cfg(feature = "test-hooks")]
        let since = self.generation;
        let (generation, complete) = cache.written_since(self.generation, &mut written);
        self.generation = generation;
        #[cfg(feature = "test-hooks")]
        let kinds = cache.advances_for_diag(since, generation);
        if !complete {
            #[cfg(any(test, feature = "test-hooks"))]
            crate::vm::invalidation::refused(
                crate::vm::invalidation::Dependent::ProofBytes,
                self.proofs.len() as u64,
            );
            #[cfg(feature = "test-hooks")]
            let why = {
                use super::diag::GapKind;
                use crate::cache::advance_kind as k;
                // The first unrecorded advance names the gap; none (or none
                // retained) means the log overflowed.
                let gap = kinds.iter().find_map(|&(.., kind)| match kind {
                    k::INVALIDATE => Some(GapKind::Invalidate),
                    k::UNRECORDED_DRAIN => Some(GapKind::UnrecordedDrain),
                    k::CHILD => Some(GapKind::ChildArena),
                    k::RESET => Some(GapKind::Reset),
                    _ => None,
                });
                super::diag::ReliftCause::Gap(gap.unwrap_or(GapKind::Overflow))
            };
            #[cfg(not(feature = "test-hooks"))]
            let why = ();
            self.clear(why);
        } else if !self.proofs.is_empty() {
            // Recorded writes are drained notices, each within one code page
            // (`Memory::note_code_write_range`, or a whole page).
            let mut victims = std::mem::take(&mut self.index.victims);
            self.index.overlapping(&written, &mut victims);
            #[cfg(any(test, feature = "test-hooks"))]
            crate::vm::invalidation::refused(
                crate::vm::invalidation::Dependent::ProofBytes,
                victims.len() as u64,
            );
            for (key, _write) in &victims {
                #[cfg(feature = "test-hooks")]
                let why = if kinds.iter().any(|&(l, h, kind)| {
                    (l, h) == *_write && kind == crate::cache::advance_kind::PROMOTION
                }) {
                    super::diag::ReliftCause::Promotion
                } else {
                    // Classified when the key relifts (`diag::classify`).
                    super::diag::ReliftCause::Store(super::diag::StoreClass::Outside)
                };
                #[cfg(not(feature = "test-hooks"))]
                let why = ();
                self.remove_because(key, why, Some(*_write));
            }
            victims.clear();
            self.index.victims = victims;
        }
        written.clear();
        self.index.written = written;
        generation
    }
}

#[cfg(feature = "test-hooks")]
impl<K: ProofKey> SourceIndex<K> {
    fn remember(
        &mut self,
        key: K,
        cause: Why,
        write: Option<(u64, u64)>,
        sources: Box<[(u64, u64)]>,
    ) {
        if self.history.len() >= HISTORY && !self.history.contains_key(&key) {
            self.history.clear();
        }
        self.history.insert(
            key,
            Dropped {
                cause,
                write,
                sources,
            },
        );
    }
}

#[cfg(feature = "test-hooks")]
impl<K: ProofKey + super::diag::DiagKey, V> ProofMap<K, V> {
    pub(super) fn record_lift(
        &mut self,
        vm: &Vm,
        class: super::diag::ProofClass,
        key: &K,
        retry: Option<super::diag::RetryKind>,
        ip: u32,
        context: MachineContext,
    ) {
        use super::diag::{ReliftCause, ReliftRecord};
        let diag = &vm.live_fields.diag;
        let dropped = self.dropped(key);
        let mut cause = if let Some(retry) = retry {
            ReliftCause::Retry(retry)
        } else if self.proofs.contains_key(key) {
            ReliftCause::Permit
        } else {
            dropped.map_or(ReliftCause::First, |d| d.cause)
        };
        let mut instruction = None;
        let sources = dropped.map(|d| &d.sources[..]);
        let write = dropped.and_then(|d| d.write);
        if let (ReliftCause::Store(_) | ReliftCause::Promotion, Some(sources), Some(write)) =
            (cause, sources, write)
        {
            if let Some((class, found)) = super::diag::classify(vm, sources, write, ip, context) {
                if let ReliftCause::Store(_) = cause {
                    cause = ReliftCause::Store(class);
                }
                instruction = found;
            }
        }
        diag.lift(class, cause);
        if crate::churn::on() {
            crate::churn::note(crate::churn::Event::Relift {
                class,
                cause,
                bus: sources.and_then(|s| s.first()).map(|&(lo, _)| lo),
            });
        }
        let key_copy = *key;
        let (key, key_diff) = diag.key(key);
        diag.record(ReliftRecord {
            class,
            cause,
            block_ip: ip,
            block_bus: sources.and_then(|s| s.first()).map(|&(lo, _)| lo),
            write: write.map(|(lo, hi)| (lo, (hi - lo) as u32)),
            instruction,
            key,
            key_diff,
        });
        if let Some(census) = &mut self.census {
            census.lifted(&key_copy, cause);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_models_cover_chunk_and_class_boundaries() {
        // Hand-computed usable bounds, independent of the host allocator.
        // glibc includes the unsplittable 16-byte arena remainder; at its
        // default mmap threshold take the larger arena/4-KiB-mmap bound.
        // In particular, 72 can occupy either an 80- or a 96-byte chunk,
        // exposing 72 or 88 bytes. Both must fit the same charge.
        for (request, glibc, macos) in [
            (0, 0, 0),
            (1, 40, 16),
            (16, 40, 16),
            (17, 40, 32),
            (24, 40, 32),
            (25, 56, 32),
            (32, 56, 32),
            (56, 72, 64),
            (57, 88, 64),
            (64, 88, 64),
            (72, 88, 80),
            (73, 104, 80),
            (104, 120, 112),
            (200, 216, 224),
            (256, 280, 304),
            (257, 280, 320),
            (512, 536, 624),
            (1024, 1048, 1264),
            (1440, 1464, 1536),
            (16384, 16408, 20464),
            (131048, 131064, 131072),
            (131056, 135152, 131072),
            (131072, 135152, 147440),
            (135144, 135160, 147456),
            (135145, 139248, 147456),
            (262144, 266224, 278512),
        ] {
            assert_eq!(
                allocation_weight_for(request, false, 4096),
                glibc,
                "{request}"
            );
            assert_eq!(
                allocation_weight_for(request, true, 4096),
                macos,
                "{request}"
            );
        }
    }

    #[test]
    fn mmap_model_uses_the_host_page_size() {
        assert_eq!(allocation_weight_for(131072, false, 16384), 147440);
        assert_eq!(allocation_weight_for(131072, false, 65536), 196592);
    }

    #[test]
    fn shrink_models_keep_unsplittable_remainders() {
        for (before, after, glibc, macos) in [
            (72, 0, 0, 0),
            (88, 72, 104, 96),
            (104, 72, 88, 112),
            (1440, 864, 888, 1536),
            (1872, 1080, 1096, 2048),
            (2304, 1224, 1240, 2560),
        ] {
            assert_eq!(shrink_weight_for(before, after, false, 4096), glibc);
            assert_eq!(shrink_weight_for(before, after, true, 4096), macos);
        }
    }

    // A key and its group, as the paged map's context id.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    struct Grouped(u64, u64);

    impl ProofKey for Grouped {
        fn group(&self) -> Option<u64> {
            Some(self.1)
        }
    }

    #[test]
    fn paged_backing_shrinks_after_a_sweep_and_a_lower_budget_releases_it() {
        let mut map: ProofMap<Grouped, ()> = ProofMap::default();
        for n in 0..64 {
            let key = Grouped(n, 1);
            let sources = [(n * 64, 1)];
            assert!(map.prepare_paged(&key, &sources, false, 512, 1 << 20));
            map.insert(key, (), &sources, 512);
        }
        let backing = map.capacity_weight.bytes;
        assert!(backing > 4096);
        map.make_room_paged(1, 1 << 20, 0, why!(Bound), |_| false);
        assert!(map.len() <= 1);
        assert!(map.capacity_weight.bytes < backing);
        assert_eq!(map.weight(), map.capacity_weight.bytes + 512 * map.len());
        let key = Grouped(1000, 1);
        assert!(map.prepare_paged(&key, &[(0, 1)], false, 512, 4096));
        map.make_room_paged(64, 4096, 512, why!(Bound), |_| false);
        map.insert(key, (), &[(0, 1)], 512);
        assert!(map.weight() <= 4096);
        assert!(map.capacity_weight.bytes < backing);
    }

    #[test]
    fn paged_table_shrink_has_headroom_and_preserves_registrations() {
        let mut map: ProofMap<Grouped, Vec<(u64, u64)>> = ProofMap::default();
        for n in 0..1024 {
            let key = Grouped(n, n % 32);
            let sources = [(n * 64, 80)];
            assert!(map.prepare_paged(&key, &sources, false, 128, usize::MAX));
            map.insert(key, vec![(n * 64, n * 64 + 80)], &sources, 128);
        }
        let original = map.capacity_weight.bytes;
        for n in 400..1024 {
            map.remove(&Grouped(n, n % 32), why!(Bound));
        }
        assert_eq!(map.capacity_weight.bytes, original);
        assert_eq!(map.weight(), original + 400 * 128);
        let slots = (map.index.nodes.capacity(), map.index.keys.capacity());
        assert!(map.make_room_paged(400, usize::MAX, 0, why!(Bound), |_| false));
        assert_eq!(map.len(), 375);
        assert!(map.capacity_weight.bytes < original);
        assert_eq!(map.weight(), map.capacity_weight.bytes + 375 * 128);
        assert_eq!(
            slots,
            (map.index.nodes.capacity(), map.index.keys.capacity())
        );
        check(&map);
        let mut sweeps = 0;
        let mut last_shrink = [0; 5];
        for n in 1024..11024 {
            let key = Grouped(n, n % 32);
            let sources = [(n * 64, 80)];
            assert!(map.prepare_paged(&key, &sources, false, 128, usize::MAX));
            let buckets = map.capacity_weight.buckets;
            sweeps +=
                usize::from(map.make_room_paged(400, usize::MAX, 128, why!(Bound), |_| false));
            for table in 0..5 {
                if map.capacity_weight.buckets[table] < buckets[table] {
                    assert!(sweeps - last_shrink[table] >= 16);
                    last_shrink[table] = sweeps;
                }
            }
            map.insert(key, vec![(n * 64, n * 64 + 80)], &sources, 128);
            assert_eq!(map.weight(), map.capacity_weight.bytes + 128 * map.len());
        }
        assert!(sweeps > 300);
        check(&map);
        map.remove_group(7, why!(ContextEvicted));
        assert!(map.keys().all(|key| key.1 != 7));
        check(&map);
        let mut victims = Vec::new();
        map.index.overlapping(&[(0, 11024 * 64 + 80)], &mut victims);
        let keys: std::collections::HashSet<_> = victims.iter().map(|(key, _)| *key).collect();
        assert_eq!(keys.len(), map.len());
        for key in keys {
            map.remove(&key, why!(Bound));
        }
        assert_eq!(map.len(), 0);
        assert_eq!(map.weight(), map.capacity_weight.bytes);
        map.shrink_paged_tables();
        assert!(map.capacity_weight.buckets.iter().all(|&b| b <= 16));
        assert_eq!(map.weight(), map.paged_capacity());
        map.clear(why!(Bound));
        assert_eq!(map.index.shrink_cooldowns, 0);
    }

    #[test]
    fn table_shrink_uses_retained_buckets_and_waits_for_headroom() {
        let mut table = EngineMap::default();
        for n in 0..1700 {
            table.insert(n, n + 1);
        }
        let mut buckets = table.capacity().next_power_of_two();
        let mut cooldown = 0;
        assert_eq!(buckets, 2048);
        table.retain(|&key, _| key < 800);
        assert!(!shrink_table(&mut table, &mut buckets, &mut cooldown, 0));
        assert_eq!(buckets, 2048);
        table.retain(|&key, _| key < 700);
        assert!(shrink_table(&mut table, &mut buckets, &mut cooldown, 0));
        assert_eq!(buckets, 1024);
        assert_eq!(table.len(), 700);
        assert!(table.iter().all(|(&key, &value)| value == key + 1));
        table.reserve(2000);
        buckets = table.capacity().next_power_of_two();
        for _ in 0..15 {
            assert!(!shrink_table(&mut table, &mut buckets, &mut cooldown, 0));
        }
        assert!(shrink_table(&mut table, &mut buckets, &mut cooldown, 0));
        assert_eq!(buckets, 1024);
        table.clear();
        assert!(shrink_table(&mut table, &mut buckets, &mut cooldown, 0));
        assert_eq!(buckets, 0);
        assert_eq!(table.capacity(), 0);
    }

    #[test]
    fn table_shrink_rebuilds_when_tombstones_hide_backing() {
        #[derive(PartialEq, Eq)]
        struct Colliding(u64);
        impl Hash for Colliding {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
                0u64.hash(state);
            }
        }
        let mut table = EngineMap::default();
        for n in 0..112 {
            table.insert(Colliding(n), n);
        }
        let mut buckets = table.capacity().next_power_of_two();
        for n in 0..72 {
            table.remove(&Colliding(n));
        }
        assert!(table.capacity() <= table.len() + table.len() / 4);
        let mut cooldowns = 0;
        assert!(shrink_table(&mut table, &mut buckets, &mut cooldowns, 4));
        assert_eq!(buckets, 64);
        assert_eq!(table.len(), 40);
        assert_eq!(cooldowns, 15 << 16);
        assert!((72..112).all(|n| table.get(&Colliding(n)) == Some(&n)));
        table.clear();
        assert!(shrink_table(&mut table, &mut buckets, &mut cooldowns, 4));
        assert_eq!(buckets, 0);
        assert_eq!(cooldowns, 0);
    }

    // Every chain links only held proofs' nodes, both ways, from its head;
    // each proof has exactly its group node and one node per granule each
    // source range covers.
    fn check<K: ProofKey + std::fmt::Debug>(map: &ProofMap<K, Vec<(u64, u64)>>) {
        let index = &map.index;
        let mut seen = 0;
        for (group, chains) in [(false, &index.granules), (true, &index.groups)] {
            for (&chain, &first) in chains {
                let (mut n, mut prev) = (first, NONE);
                assert_ne!(n, NONE);
                while n != NONE {
                    let node = &index.nodes[n as usize];
                    assert_eq!((node.chain, node.prev), (chain, prev));
                    let key = index.keys[node.slot as usize];
                    let entry = &map.proofs[&key];
                    assert_eq!(entry.slot, node.slot);
                    if group {
                        assert_eq!(entry.group, n);
                        assert_eq!(key.group(), Some(chain));
                    }
                    seen += 1;
                    (prev, n) = (n, node.next);
                }
            }
        }
        let mut expected = 0;
        for (key, entry) in &map.proofs {
            let ranges = &entry.proof;
            let mut granules: Vec<(u64, u8, u8)> = merged(ranges.iter().copied())
                .flat_map(|(lo, hi)| granules(lo, hi))
                .collect();
            let mut n = entry.spans;
            let mut found = Vec::new();
            while n != NONE {
                let node = &index.nodes[n as usize];
                assert_eq!(node.slot, entry.slot);
                found.push((node.chain, node.lo, node.hi));
                n = node.sibling;
            }
            granules.sort_unstable();
            found.sort_unstable();
            assert_eq!(found, granules, "{key:?}");
            expected += granules.len() + usize::from(key.group().is_some());
        }
        assert_eq!(seen, expected);
        // The free list holds the rest.
        let (mut free, mut n) = (0, index.free);
        while n != NONE {
            free += 1;
            n = index.nodes[n as usize].next;
        }
        assert_eq!(seen + free, index.nodes.len());
        assert_eq!(map.proofs.len() + index.free_keys.len(), index.keys.len());
    }

    #[test]
    fn unpaged_second_chance_removes_a_quarter_and_keeps_hot_proofs() {
        let mut map: ProofMap<u64, bool> = ProofMap::default();
        for key in 0..64 {
            map.insert(key, key < 8, &[(key * 64, 1)], 1);
        }
        for key in 0..4 {
            assert!(map.get(&key).is_some());
        }
        assert!(map.make_room(64, usize::MAX, 1, why!(Bound), |hot| *hot));
        assert_eq!(map.len(), 48);
        assert!((0..8).all(|key| map.contains_key(&key)));
    }

    #[test]
    fn skewed_cold_weights_never_require_a_protected_victim() {
        for seed in 0..256 {
            let mut map: ProofMap<u64, bool> = ProofMap::default();
            for key in 0..64 {
                let weight = if key != 0 && key % 11 == 0 { 1000 } else { 1 };
                map.insert(key, key < 8, &[(key * 64, 1)], weight);
            }
            for key in 0..4 {
                assert!(map.get(&key).is_some());
            }
            map.version = ProofMapVersion::new(seed);
            let budget = map.weight() + 1;
            assert!(map.make_room_paged(64, budget, 1, why!(Bound), |hot| *hot));
            assert!(
                (0..8).all(|key| map.contains_key(&key)),
                "protected proof dropped at seed {seed}"
            );
            assert!(map.len() <= 60);
            assert!(map.weight() < budget - budget / 16);
        }
    }

    #[test]
    fn changing_hotness_cannot_change_the_candidate_count_mid_sweep() {
        let mut map: ProofMap<u64, ()> = ProofMap::default();
        for key in 0..64 {
            map.insert(key, (), &[(key * 64, 1)], 1);
        }
        let calls = Cell::new(0);
        map.make_room_paged(64, usize::MAX, 1, why!(Bound), |_| {
            let n = calls.get();
            calls.set(n + 1);
            n < 64
        });
        assert_eq!(calls.get(), 64);
        assert_eq!(map.len(), 60);
    }

    #[test]
    fn overfull_cycles_hit_at_least_half_and_choose_deterministically() {
        for capacity in [64, 256, 1024] {
            let working = capacity * 5 / 4;
            let mut maps: [ProofMap<u64, ()>; 2] = std::array::from_fn(|_| ProofMap::default());
            let mut total = 0;
            for turn in 0..20 {
                let mut hits = [0; 2];
                for (i, map) in maps.iter_mut().enumerate() {
                    for key in 0..working as u64 {
                        if map.get(&key).is_some() {
                            hits[i] += 1;
                        } else {
                            map.make_room_paged(capacity, usize::MAX, 1, why!(Bound), |_| false);
                            map.insert(key, (), &[(key * 64, 1)], 1);
                        }
                    }
                }
                assert_eq!(hits[0], hits[1]);
                assert!(maps[0].keys().all(|key| maps[1].contains_key(key)));
                if turn != 0 {
                    total += hits[0];
                }
            }
            eprintln!("capacity {capacity}: {total}/{} resolves hit", working * 20);
            assert!(
                total * 2 >= working * 20,
                "capacity {capacity}: {total} / {}",
                working * 20
            );
        }
    }

    // A paged lift's per-instruction ranges, contiguous within a page,
    // register one node per granule they cover, and `index_weight` counts
    // the nodes and the key's slot.
    #[test]
    fn contiguous_instruction_ranges_register_one_node_per_granule() {
        let mut map: ProofMap<Grouped, Vec<(u64, u64)>> = ProofMap::default();
        // 20 instructions of 1-6 bytes from 1030h to 1072h.
        let mut sources = Vec::new();
        let mut at = 0x1030u64;
        for i in 0..20u32 {
            let len = 1 + i % 6;
            sources.push((at, len));
            at += u64::from(len);
        }
        let key = Grouped(1, 2);
        let node = std::mem::size_of::<Node>();
        assert_eq!(node, 32);
        // Granules 40h and 41h, and the group node.
        assert_eq!(
            index_weight(&key, &sources),
            3 * node + std::mem::size_of::<Grouped>()
        );
        map.insert(key, vec![(0x1030, at)], &sources, 1);
        check(&map);
        assert_eq!(map.index.nodes.len(), 3);
    }

    // The index finds exactly the proofs a brute-force overlap test names,
    // across inserts, replacements, removals, group drops and write drops
    // of proofs over one to three ranges, many sharing granules and pages.
    #[test]
    fn the_granule_index_names_exactly_the_overlapped_proofs() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let mut map: ProofMap<Grouped, Vec<(u64, u64)>> = ProofMap::default();
        for step in 0..20_000 {
            match next(10) {
                0..=4 => {
                    let key = Grouped(next(600), next(8));
                    let ranges: Vec<(u64, u32)> = if next(2) == 0 {
                        // A paged lift's: one range per instruction.
                        let mut at = next(0x3000);
                        (0..1 + next(8))
                            .map(|_| {
                                let len = next(15) as u32;
                                at += u64::from(len);
                                (at - u64::from(len), len)
                            })
                            .collect()
                    } else {
                        (0..1 + next(3))
                            .map(|_| (next(0x3000), next(200) as u32))
                            .collect()
                    };
                    let proof = ranges
                        .iter()
                        .map(|&(lo, len)| (lo, lo + u64::from(len)))
                        .collect();
                    map.insert(key, proof, &ranges, 1);
                }
                5 => map.remove(&Grouped(next(600), next(8)), why!(First)),
                6 if step % 7 == 0 => {
                    let group = next(8);
                    map.remove_group(group, why!(ContextEvicted));
                    assert!(map.keys().all(|key| key.1 != group));
                }
                _ => {
                    let written: Vec<(u64, u64)> = (0..1 + next(3))
                        .map(|_| {
                            let lo = next(0x3000);
                            (lo, lo + next(8))
                        })
                        .collect();
                    // An empty write or source range holds no byte.
                    let overlaps = |ranges: &[(u64, u64)]| {
                        ranges.iter().any(|&(a, b)| {
                            written
                                .iter()
                                .any(|&(lo, hi)| lo < hi && a < b && a < hi && lo < b)
                        })
                    };
                    let mut expected: Vec<Grouped> = map
                        .entries()
                        .filter(|(_, ranges)| overlaps(ranges))
                        .map(|(key, _)| *key)
                        .collect();
                    let mut victims = Vec::new();
                    map.index.overlapping(&written, &mut victims);
                    let mut found: Vec<Grouped> = victims.iter().map(|&(key, _)| key).collect();
                    for (key, write) in &victims {
                        assert!(written.contains(write));
                        map.remove_because(key, why!(First), Some(*write));
                    }
                    let order = |a: &Grouped, b: &Grouped| (a.0, a.1).cmp(&(b.0, b.1));
                    expected.sort_unstable_by(order);
                    found.sort_unstable_by(order);
                    found.dedup();
                    assert_eq!(found, expected, "step {step}: {written:?}");
                }
            }
            if step % 97 == 0 {
                check(&map);
            }
        }
        check(&map);
        map.clear(why!(First));
        check(&map);
        assert!(map.index.nodes.is_empty());
    }
}
