//! A jitdump writer for host profilers (decision-35 §5). Like
//! [`PerfMap`](crate::perfmap::PerfMap) it opens no file and reads no environment:
//! the embedder supplies the sink, the process id and the clock.
//!
//! The format is version 1 of Linux's jitdump (Linux
//! `tools/perf/Documentation/jitdump-specification.txt`; layouts
//! `tools/perf/util/jitdump.h`), which `perf inject --jit` and samply read. Each
//! published unit becomes one `JIT_CODE_LOAD` named by
//! [`GuestUnit::symbol`](x86jit_core::GuestUnit::symbol), with its generation as
//! `code_index`. A later unit loaded at an address supersedes the earlier one by
//! timestamp, so a released unit needs no record; units never move, so there is no
//! `JIT_CODE_MOVE`.
//!
//! The writer follows the lifecycle observer and holds no code, so units are
//! retired and their storage reused exactly as without it.
//!
//! ```no_run
//! use std::{fs::File, sync::Arc};
//! use x86jit_cranelift::jitdump::{monotonic_ns, Jitdump};
//! use x86jit_cranelift::JitBackend;
//!
//! let pid = std::process::id();
//! // Profilers recognise the file by this name.
//! let file = File::options()
//!     .read(true)
//!     .write(true)
//!     .create(true)
//!     .truncate(true)
//!     .open(format!("jit-{pid}.dump"))?;
//! // `perf record` (and samply on Linux) learns of the file from an executable
//! // mapping of it. samply on macOS sees it opened and needs none.
//! #[cfg(target_os = "linux")]
//! unsafe {
//!     use std::os::fd::AsRawFd;
//!     let length = 4096;
//!     let mark = libc::mmap(
//!         std::ptr::null_mut(),
//!         length,
//!         libc::PROT_READ | libc::PROT_EXEC,
//!         libc::MAP_PRIVATE,
//!         file.as_raw_fd(),
//!         0,
//!     );
//!     assert_ne!(mark, libc::MAP_FAILED);
//! }
//! let dump = Arc::new(Jitdump::new(file, pid, monotonic_ns)?);
//! let backend = JitBackend::new();
//! backend.set_code_lifecycle_observer(move |event| dump.record(event));
//! # Ok::<(), std::io::Error>(())
//! ```

use std::collections::VecDeque;
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, MutexGuard};

use crate::{drop_observer_value, reclamation, CodeLifecycleEvent, CodeLifecycleKind};

// jitdump-specification.txt, "File Header Format" and "Record Header Format".
const MAGIC: u32 = 0x4a69_5444; // "JiTD"
const VERSION: u32 = 1;
const HEADER_LEN: u32 = 40;
const JIT_CODE_LOAD: u32 = 0;
const JIT_CODE_CLOSE: u32 = 3;
const RECORD_HEADER_LEN: usize = 16;
const LOAD_LEN: usize = RECORD_HEADER_LEN + 40;

// ELF `e_machine` values (System V gABI, "ELF Header").
#[cfg(target_arch = "x86_64")]
const ELF_MACHINE: u32 = 62; // EM_X86_64
#[cfg(target_arch = "aarch64")]
const ELF_MACHINE: u32 = 183; // EM_AARCH64
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const ELF_MACHINE: u32 = 0; // EM_NONE

/// How much may wait for a sink another thread is writing to.
const BACKLOG: usize = 16 << 20;

/// Writes a jitdump of the units a backend publishes. Share one among the
/// backends of a process: a process has one jitdump, and it ends with the close
/// record written when the writer drops.
///
/// No lock is held while the sink is written: one thread writes, and a record
/// another thread makes meanwhile, or the sink itself by compiling, is queued for
/// it. So a sink may compile on this thread. It must not wait for a background
/// compile: the sink may run on the worker that still has to publish it.
/// It must not record endlessly: the writing thread returns to its own work when
/// the queue is empty.
///
/// Profiler output must not interrupt compilation. A sink that fails or panics
/// ends the dump: it is not written again, not even with the close record, so the
/// file holds whole records and at most one cut short at its end, where readers
/// stop. [`Self::lost`] counts what is missing.
pub struct Jitdump<W: Write + Send> {
    state: Mutex<State>,
    /// Locked only by the thread that set `State::writing`.
    sink: Mutex<W>,
    pid: u32,
    clock: Box<dyn Fn() -> u64 + Send + Sync>,
    copy_code: bool,
}

#[derive(Default)]
struct State {
    /// Whole records, in file order.
    queue: VecDeque<Vec<u8>>,
    /// Bytes in `queue`.
    queued: usize,
    writing: bool,
    failed: bool,
    last: u64,
    lost: u64,
}

impl<W: Write + Send> Jitdump<W> {
    /// Write the file header to `sink`. `pid` is the process's id. `clock` gives
    /// nanoseconds and must be the clock the profiler stamps its samples with:
    /// [`monotonic_ns`] is. It must not panic: a record whose time cannot be read
    /// is lost uncounted.
    pub fn new(
        mut sink: W,
        pid: u32,
        clock: impl Fn() -> u64 + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        let mut header = Vec::with_capacity(HEADER_LEN as usize);
        for word in [MAGIC, VERSION, HEADER_LEN, ELF_MACHINE, 0, pid] {
            header.extend(word.to_ne_bytes());
        }
        // Flags: the timestamps are not the architecture's own counter.
        let started = clock();
        for word in [started, 0] {
            header.extend(word.to_ne_bytes());
        }
        sink.write_all(&header)?;
        Ok(Self {
            state: Mutex::new(State {
                last: started,
                ..State::default()
            }),
            sink: Mutex::new(sink),
            pid,
            clock: Box::new(clock),
            copy_code: false,
        })
    }

    /// Record each unit's host code instead of as many zero bytes, so that a
    /// profiler can annotate it. The code carries host addresses of this process.
    /// It is copied only where it is certainly the unit's: in the unit's own
    /// Publish callback, on the thread the callback runs on. An event recorded
    /// later, elsewhere or changed keeps zero bytes.
    pub fn with_code_bytes(mut self) -> Self {
        self.copy_code = true;
        self
    }

    /// Records missing from the dump: those after its sink failed, the one it
    /// failed in, and those past 16 MiB waiting for a slow sink.
    pub fn lost(&self) -> u64 {
        self.state().lost
    }

    /// Record a lifecycle event. Retire and Release write nothing.
    pub fn record(&self, event: CodeLifecycleEvent) {
        if event.kind != CodeLifecycleKind::Publish {
            return;
        }
        let name = event.code.guest.symbol();
        let code_len = event.unit.host_len() as usize;
        let total = LOAD_LEN + name.len() + 1 + code_len;
        if u32::try_from(total).is_err() || total > BACKLOG {
            self.state().lost += 1;
            return;
        }
        let mut body = Vec::with_capacity(total - RECORD_HEADER_LEN);
        for word in [self.pid, thread_id().unwrap_or(self.pid)] {
            body.extend(word.to_ne_bytes());
        }
        // vma and code_addr: the code runs where it was written.
        let address = event.unit.host_start() as u64;
        for word in [address, address, code_len as u64, event.unit.generation()] {
            body.extend(word.to_ne_bytes());
        }
        body.extend(name.as_bytes());
        body.push(0);
        if self.copy_code {
            body.extend(reclamation::published_code(event.unit).unwrap_or_default());
        }
        body.resize(total - RECORD_HEADER_LEN, 0);
        self.append(JIT_CODE_LOAD, &body);
        self.drain();
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queue a record behind those already queued.
    fn append(&self, id: u32, body: &[u8]) {
        let total = RECORD_HEADER_LEN + body.len();
        let now = (self.clock)();
        let mut record = Vec::with_capacity(total);
        record.extend(id.to_ne_bytes());
        record.extend((total as u32).to_ne_bytes());
        let mut state = self.state();
        if state.failed || state.queued + total > BACKLOG {
            state.lost += u64::from(id == JIT_CODE_LOAD);
            return;
        }
        // Timestamps follow the file's order: a thread that read the clock first
        // may come here second.
        state.last = state.last.max(now);
        record.extend(state.last.to_ne_bytes());
        record.extend(body);
        state.queued += total;
        state.queue.push_back(record);
    }

    /// Write the queue, unless a thread already does, this one included.
    fn drain(&self) {
        let mut state = self.state();
        if state.writing {
            return;
        }
        state.writing = true;
        while let Some(record) = state.queue.pop_front() {
            state.queued -= record.len();
            drop(state);
            // The error drops inside: its destructor is the sink's code too.
            let written = catch_unwind(AssertUnwindSafe(|| {
                self.sink
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .write_all(&record)
                    .is_err()
            }));
            let failed = match written {
                Ok(failed) => failed,
                Err(payload) => {
                    drop_observer_value(payload);
                    true
                }
            };
            state = self.state();
            if failed {
                state.failed = true;
                state.lost += 1 + state.queue.len() as u64;
                state.queue.clear();
                state.queued = 0;
            }
        }
        state.writing = false;
    }
}

impl<W: Write + Send> Drop for Jitdump<W> {
    fn drop(&mut self) {
        // The clock may panic as the sink may; a drop must not.
        let closed = catch_unwind(AssertUnwindSafe(|| {
            self.append(JIT_CODE_CLOSE, &[]);
            self.drain();
            let failed = self.state().failed;
            if !failed {
                let mut sink = self.sink.lock().unwrap_or_else(|e| e.into_inner());
                let _ = sink.flush();
            }
        }));
        if let Err(payload) = closed {
            drop_observer_value(payload);
        }
    }
}

/// Nanoseconds of the clock host profilers stamp samples with: `CLOCK_MONOTONIC`
/// on Linux (`perf record -k CLOCK_MONOTONIC`, samply), and on macOS `CLOCK_UPTIME_RAW`,
/// `mach_absolute_time` in nanoseconds (samply).
pub fn monotonic_ns() -> u64 {
    #[cfg(unix)]
    {
        #[cfg(target_vendor = "apple")]
        const CLOCK: libc::clockid_t = libc::CLOCK_UPTIME_RAW;
        #[cfg(not(target_vendor = "apple"))]
        const CLOCK: libc::clockid_t = libc::CLOCK_MONOTONIC;
        let mut time = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `time` is a valid timespec to fill.
        unsafe { libc::clock_gettime(CLOCK, &mut time) };
        time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
    }
    #[cfg(not(unix))]
    {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_nanos() as u64
    }
}

/// The calling thread's host id, truncated to the format's 32 bits.
fn thread_id() -> Option<u32> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // SAFETY: gettid takes no argument and cannot fail.
        Some(unsafe { libc::syscall(libc::SYS_gettid) } as u32)
    }
    #[cfg(target_vendor = "apple")]
    {
        let mut id = 0;
        // SAFETY: thread 0 names the calling thread, and `id` is valid to fill.
        (unsafe { libc::pthread_threadid_np(0, &mut id) } == 0).then_some(id as u32)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    None
}

#[cfg(test)]
mod tests;
