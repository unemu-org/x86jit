//! Test-only: the port I/O census (bead xj-eio.4). Every port transfer of a
//! vCPU, by port: reads and writes by width, the elements of INS/OUTS
//! string instructions and how many elements each such instruction moved,
//! and whether the run's device handler served the transfer in place or it
//! left the run as an `Exit::PortIo` for the embedder.
//!
//! A transfer ends in exactly one of two places: the handler call that
//! serves it (`device::Run::settle` after an issued handoff, or the in-block
//! `device::serve` of a compiled IN or OUT and of an unpaged Checked walk's),
//! or the run's return with `Exit::PortIo` (`Vcpu::run_engine_devices`).
//! A compiled IN or OUT the hook does not serve defers to the interpreter,
//! which issues its handoff, so both engines are counted at these points.
//! The interpreters mark a string element where they issue it
//! (`string_element`), and the transfer that follows counts as one.
//!
//! While a run is in progress the vCPU's census sits in a thread-local slot,
//! as the handler calls reach no vCPU; the run returns it. Recorded only
//! while `Vcpu::enable_port_census_for_test` is on; compiled only with
//! test-hooks. Before any vCPU enables it, a recording site pays one load.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Set once any vCPU of the process enables the census.
static ON: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The census of the vCPU this thread runs, during its run.
    static CURRENT: RefCell<Option<Box<PortCensus>>> = const { RefCell::new(None) };
}

/// One port's row of [`PortCensus::ports`].
#[doc(hidden)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortStats {
    /// Reads (IN, INS elements) by width: 1, 2 and 4 bytes.
    pub reads: [u64; 3],
    /// Writes (OUT, OUTS elements) by width: 1, 2 and 4 bytes.
    pub writes: [u64; 3],
    /// Of the reads and writes, the elements of INS/OUTS (REP or not).
    pub string: u64,
    /// String instructions on this port by the elements each moved before
    /// it completed or another string instruction began, bucketed as
    /// [`PortStats::TRANSFER_BUCKETS`].
    pub transfers: [u64; 4],
    /// Transfers the run's device handler served in place.
    pub served: u64,
    /// Of `served`, those a compiled IN or OUT served from its block.
    pub compiled: u64,
    /// Transfers handed to the embedder as `Exit::PortIo`.
    pub exited: u64,
}

impl PortStats {
    /// The element counts of [`PortStats::transfers`]' buckets.
    pub const TRANSFER_BUCKETS: [&'static str; 4] = ["1", "2-16", "17-256", "257+"];

    /// Every read and write.
    pub fn total(&self) -> u64 {
        self.reads.iter().chain(&self.writes).sum()
    }
}

/// Test-only: a vCPU's port transfers, by port.
#[doc(hidden)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortCensus {
    pub ports: BTreeMap<u16, PortStats>,
    // The string instruction in progress: its IP, port and elements so far.
    open: Option<(u64, u16, u64)>,
    // The interpreter issued a string element whose transfer is not yet
    // counted.
    pending: bool,
}

/// Where a transfer ended.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// The handler served it after an issued handoff, or in an
    /// interpreted block.
    Served,
    /// The handler served a compiled IN or OUT from its block.
    Compiled,
    /// It left the run for the embedder.
    Exited,
}

impl PortCensus {
    /// The `top` ports by transfers, as text.
    pub fn report(&self, top: usize) -> String {
        let mut out = String::new();
        let all: u64 = self.ports.values().map(PortStats::total).sum();
        let _ = writeln!(
            out,
            "port census: {all} transfers over {} ports",
            self.ports.len()
        );
        let mut rows: Vec<_> = self.ports.iter().collect();
        rows.sort_by_key(|(port, s)| (std::cmp::Reverse(s.total()), **port));
        for (port, s) in rows.into_iter().take(top) {
            let _ = writeln!(
                out,
                "  {port:#06x} {:>10} ({:.1} %) in b/w/d {:?} out b/w/d {:?} string {} \
                 transfers {} {:?} served {} (compiled {}) exited {}",
                s.total(),
                100.0 * s.total() as f64 / all.max(1) as f64,
                s.reads,
                s.writes,
                s.string,
                PortStats::TRANSFER_BUCKETS.join("/"),
                s.transfers,
                s.served,
                s.compiled,
                s.exited,
            );
        }
        out
    }

    fn close(&mut self) {
        if let Some((_, port, elements)) = self.open.take() {
            let bucket = match elements {
                0 | 1 => 0,
                2..=16 => 1,
                17..=256 => 2,
                _ => 3,
            };
            self.ports.entry(port).or_default().transfers[bucket] += 1;
        }
    }
}

#[inline(always)]
fn with(f: impl FnOnce(&mut PortCensus)) {
    if !ON.load(Relaxed) {
        return;
    }
    CURRENT.with(|slot| {
        if let Some(census) = slot.borrow_mut().as_deref_mut() {
            f(census);
        }
    });
}

/// An interpreter issues an INS/OUTS element of the string instruction at
/// `ip` on `port`; `last` when it completes the instruction.
#[cold]
#[inline(never)]
pub(crate) fn string_element(ip: u64, port: u16, last: bool) {
    with(|census| {
        census.pending = true;
        match &mut census.open {
            Some((open_ip, open_port, elements)) if *open_ip == ip && *open_port == port => {
                *elements += 1;
            }
            _ => {
                census.close();
                census.open = Some((ip, port, 1));
            }
        }
        if last {
            census.close();
        }
    });
}

/// A transfer of `size` bytes on `port` ended as `outcome`.
#[cold]
#[inline(never)]
pub(crate) fn transfer(port: u16, size: u8, write: bool, outcome: Outcome) {
    with(|census| {
        let string = std::mem::take(&mut census.pending);
        let stats = census.ports.entry(port).or_default();
        let width = match size {
            1 => 0,
            2 => 1,
            _ => 2,
        };
        if write {
            stats.writes[width] += 1;
        } else {
            stats.reads[width] += 1;
        }
        stats.string += u64::from(string);
        match outcome {
            Outcome::Served => stats.served += 1,
            Outcome::Compiled => {
                stats.served += 1;
                stats.compiled += 1;
            }
            Outcome::Exited => stats.exited += 1,
        }
    });
}

/// A run's hold of the thread's census slot (`enter`).
pub(crate) struct Entered(Option<Box<PortCensus>>);

/// At a run's entry: move `slot`, the vCPU's census, into the thread's
/// slot, keeping what it held (a vCPU run inside another's). `None`, and
/// nothing moved, while no vCPU has enabled the census.
#[inline(always)]
pub(crate) fn enter(slot: &mut Option<Box<PortCensus>>) -> Option<Entered> {
    if !ON.load(Relaxed) {
        return None;
    }
    Some(enter_slow(slot))
}

#[cold]
#[inline(never)]
fn enter_slow(slot: &mut Option<Box<PortCensus>>) -> Entered {
    Entered(CURRENT.with(|current| current.replace(slot.take())))
}

/// At the run's return with `exit`: count an `Exit::PortIo`, and move the
/// census back to `slot`.
#[cold]
#[inline(never)]
pub(crate) fn leave(
    entered: Entered,
    slot: &mut Option<Box<PortCensus>>,
    exit: Option<&crate::Exit>,
) {
    if let Some(&crate::Exit::PortIo {
        port, size, dir, ..
    }) = exit
    {
        transfer(port, size, dir == crate::PortDir::Out, Outcome::Exited);
    }
    *slot = CURRENT.with(|current| current.replace(entered.0));
    if let Some(census) = slot.as_deref_mut() {
        census.pending = false;
    }
}

impl super::Vcpu {
    /// Test-only: record [`PortCensus`] on this vCPU from its next run on.
    /// While no vCPU of the process has it on, a run and a port transfer
    /// pay one load of a process-wide flag.
    #[doc(hidden)]
    pub fn enable_port_census_for_test(&mut self) {
        ON.store(true, Relaxed);
        self.port_census.get_or_insert_with(Box::default);
    }

    /// Test-only: the port census, if it was enabled.
    #[doc(hidden)]
    pub fn port_census_for_test(&self) -> Option<PortCensus> {
        self.port_census.as_deref().cloned()
    }

    /// Test-only: the port census since it was enabled or last taken,
    /// restarting its counts: one interval of a live capture. A string
    /// instruction in progress stays open.
    #[doc(hidden)]
    pub fn take_port_census_for_test(&mut self) -> Option<PortCensus> {
        let census = self.port_census.as_deref_mut()?;
        let ports = std::mem::take(&mut census.ports);
        Some(PortCensus {
            ports,
            open: None,
            pending: false,
        })
    }
}
