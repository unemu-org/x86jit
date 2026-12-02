//! Test-only: the proof-map census (bead xj-to9.153). What the paged and the
//! unpaged (Flat32 and Segmented) proof maps of one vCPU hold, how often
//! their bounds sweep and what each sweep removes, how lookups fare and why
//! proofs are lifted, including the lifts of keys a sweep evicted earlier.
//! Recorded only while `Vcpu::enable_proof_map_census_for_test` is on;
//! compiled only with test-hooks.
use super::diag::{ReliftCause, CAUSES};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};

/// Evicted keys a map's census remembers to name re-resolves: the set is
/// cleared when it reaches this size.
const EVICTED: usize = 1 << 16;

/// One proof map's counts since the census was enabled or last taken. The
/// first five fields describe the map when the census was read.
#[doc(hidden)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProofMapStats {
    /// Proofs held.
    pub entries: usize,
    /// Their weight in bytes (IR, source index and instruction tables), the
    /// sum the byte budget bounds.
    pub bytes: usize,
    /// The bytes the map's source index holds at capacity.
    pub index_bytes: usize,
    /// The proof count bound.
    pub bound: usize,
    /// The byte budget.
    pub budget: usize,
    /// Bound sweeps: the calls that found the map at its count bound or
    /// over its budget.
    pub sweeps: u64,
    /// Entries the sweeps visited (each pass over the map counts every
    /// entry): the sweeps' cost.
    pub visited: u64,
    /// Entries the sweeps removed.
    pub swept: u64,
    /// Of `swept`, the hot ones (used since the last sweep or held by a link
    /// or a running walk) the fallback pass removed when too few were cold.
    pub swept_hot: u64,
    /// Every removed entry, sweeps included, by cause, indexed as
    /// `ReliftCause::ALL`.
    pub removed: [u64; CAUSES],
    /// Resolver lookups that found a proof.
    pub hits: u64,
    /// Resolver lookups that found none.
    pub misses: u64,
    /// Proof lifts by cause, indexed as `ReliftCause::ALL`.
    pub lifts: [u64; CAUSES],
    /// Lifts of a key a sweep evicted earlier (remembered for the last
    /// 65,536 evictions).
    pub reresolved: u64,
}

impl ProofMapStats {
    fn report(&self, out: &mut String, name: &str, top: usize) {
        let lookups = self.hits + self.misses;
        let _ = writeln!(
            out,
            "  {name}: {} of {} entries, {} of {} bytes (index {}); {} sweeps visiting {} \
             removed {} ({} hot); {} hits {} misses ({:.1} % hit); {} re-resolved",
            self.entries,
            self.bound,
            self.bytes,
            self.budget,
            self.index_bytes,
            self.sweeps,
            self.visited,
            self.swept,
            self.swept_hot,
            self.hits,
            self.misses,
            100.0 * self.hits as f64 / lookups.max(1) as f64,
            self.reresolved,
        );
        for (label, counts) in [("removed", &self.removed), ("lifts", &self.lifts)] {
            let mut rows: Vec<_> = ReliftCause::ALL
                .iter()
                .zip(counts)
                .filter(|(_, &n)| n != 0)
                .collect();
            rows.sort_by_key(|(_, &n)| std::cmp::Reverse(n));
            let total: u64 = counts.iter().sum();
            let _ = write!(out, "    {label} {total}:");
            for (cause, n) in rows.into_iter().take(top) {
                let _ = write!(out, " {cause:?} {n};");
            }
            out.push('\n');
        }
    }
}

/// Test-only: the proof-map census of a vCPU, its unpaged and paged maps.
#[doc(hidden)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProofMapCensus {
    /// The unpaged Flat32 and Segmented map (`flat32.rs`).
    pub unpaged: ProofMapStats,
    /// The paged map (`paging.rs`).
    pub paged: ProofMapStats,
}

impl ProofMapCensus {
    /// The census as text, with each map's `top` causes of removal and lift.
    pub fn report(&self, top: usize) -> String {
        let mut out = String::from("proof-map census:\n");
        self.unpaged.report(&mut out, "unpaged", top);
        self.paged.report(&mut out, "paged", top);
        out
    }
}

/// One map's recorder (`ProofMap::census`).
#[derive(Default)]
pub(super) struct MapCensus {
    pub(super) stats: ProofMapStats,
    pub(super) hits: Cell<u64>,
    pub(super) misses: Cell<u64>,
    evicted: std::collections::HashSet<u64>,
}

fn fingerprint<K: Hash>(key: &K) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish()
}

impl MapCensus {
    /// A proof of `key` left the map for `why`.
    pub(super) fn removed<K: Hash>(&mut self, key: &K, why: ReliftCause) {
        self.stats.removed[why.index()] += 1;
        if why == ReliftCause::Bound {
            if self.evicted.len() >= EVICTED {
                self.evicted.clear();
            }
            self.evicted.insert(fingerprint(key));
        }
    }

    /// `key` is lifted for `why`.
    pub(super) fn lifted<K: Hash>(&mut self, key: &K, why: ReliftCause) {
        self.stats.lifts[why.index()] += 1;
        if !self.evicted.is_empty() && self.evicted.remove(&fingerprint(key)) {
            self.stats.reresolved += 1;
        }
    }

    /// The counts, with the map's shape filled in; `take` restarts them
    /// (the evicted keys are kept).
    pub(super) fn read(&mut self, take: bool, shape: [usize; 5]) -> ProofMapStats {
        let stats = self.snapshot(shape);
        if take {
            self.stats = ProofMapStats::default();
            self.hits.set(0);
            self.misses.set(0);
        }
        stats
    }

    pub(super) fn snapshot(
        &self,
        [entries, bytes, index_bytes, bound, budget]: [usize; 5],
    ) -> ProofMapStats {
        ProofMapStats {
            entries,
            bytes,
            index_bytes,
            bound,
            budget,
            hits: self.hits.get(),
            misses: self.misses.get(),
            ..self.stats.clone()
        }
    }
}

impl crate::Vcpu {
    /// Test-only: record [`ProofMapCensus`] on this vCPU's unpaged and
    /// paged proof maps from now on. While it is off, a lookup, a removal
    /// and a sweep pay one test of an empty option.
    #[doc(hidden)]
    pub fn enable_proof_map_census_for_test(&mut self) {
        let execution = self
            .legacy_execution
            .get_or_insert_with(|| Box::new(super::Execution::new()));
        execution.flat32.enable_census();
        super::paging::paging_state(&mut execution.paging).enable_census();
    }

    /// Test-only: the proof-map census, if it was enabled.
    #[doc(hidden)]
    pub fn proof_map_census_for_test(&self) -> Option<ProofMapCensus> {
        let execution = self.legacy_execution.as_ref()?;
        Some(ProofMapCensus {
            unpaged: execution.flat32.census()?,
            paged: execution.paging.as_ref()?.census()?,
        })
    }

    /// Test-only: the proof-map census since it was enabled or last taken,
    /// restarting its counts: one interval of a live capture.
    #[doc(hidden)]
    pub fn take_proof_map_census_for_test(&mut self) -> Option<ProofMapCensus> {
        let execution = self.legacy_execution.as_mut()?;
        Some(ProofMapCensus {
            unpaged: execution.flat32.take_census()?,
            paged: execution.paging.as_mut()?.take_census()?,
        })
    }
}
