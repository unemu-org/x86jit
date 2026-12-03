use super::*;
use crate::reclamation::published_code;
use crate::{CompiledCode, JitBackend, Shared};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use x86jit_core::code_lifetime::CodeUnit;
use x86jit_core::lift::{lift_block, FetchAddr};
use x86jit_core::{
    Backend, CachedBlock, CpuMode, Exit, GuestUnit, IrBlock, IrRegion, MemConsistency, Prot, Reg,
    RegionKind, TierUpRequest, TierUpSubmit, TierUpUnit, Vm, VmConfig,
};

/// What a sink does once it has taken its limit of bytes.
#[derive(Clone, Copy, Default)]
enum Full {
    #[default]
    Error,
    Panic,
}

/// A sink the test reads while the writer owns it.
#[derive(Clone, Default)]
struct Sink {
    bytes: Arc<Mutex<Vec<u8>>>,
    /// Refuse any write past this many bytes, after taking what fits.
    limit: Option<usize>,
    full: Full,
}

impl Write for Sink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        let room = self.limit.map_or(buf.len(), |limit| limit - bytes.len());
        let taken = room.min(buf.len());
        if taken == 0 && !buf.is_empty() {
            match self.full {
                Full::Error => return Err(std::io::ErrorKind::StorageFull.into()),
                Full::Panic => panic!("sink panic"),
            }
        }
        bytes.extend(&buf[..taken]);
        Ok(taken)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// One record, as jitdump-specification.txt lays it out.
#[derive(Debug, PartialEq, Eq)]
enum Record {
    Load {
        pid: u32,
        tid: u32,
        vma: u64,
        address: u64,
        index: u64,
        name: String,
        code: Vec<u8>,
    },
    Close,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take(&mut self, len: usize) -> &[u8] {
        let (head, tail) = self.0.split_at(len);
        self.0 = tail;
        head
    }
    fn word32(&mut self) -> u32 {
        u32::from_ne_bytes(self.take(4).try_into().unwrap())
    }
    fn word64(&mut self) -> u64 {
        u64::from_ne_bytes(self.take(8).try_into().unwrap())
    }
}

/// Parse a whole dump: its pid and its timestamped records.
fn parse(bytes: &[u8]) -> (u32, u64, Vec<(u64, Record)>) {
    let mut file = Reader(bytes);
    assert_eq!(file.word32(), 0x4a69_5444);
    assert_eq!(file.word32(), 1);
    assert_eq!(file.word32(), 40);
    assert_eq!(file.word32(), ELF_MACHINE);
    assert_eq!(file.word32(), 0);
    let pid = file.word32();
    let started = file.word64();
    assert_eq!(file.word64(), 0);
    let mut records = Vec::new();
    while !file.0.is_empty() {
        let id = file.word32();
        let total = file.word32() as usize;
        let stamp = file.word64();
        let mut body = Reader(file.take(total - 16));
        let record = match id {
            0 => {
                let (pid, tid) = (body.word32(), body.word32());
                let (vma, address) = (body.word64(), body.word64());
                let (size, index) = (body.word64() as usize, body.word64());
                let nul = body.0.iter().position(|&byte| byte == 0).unwrap();
                let name = String::from_utf8(body.take(nul).to_vec()).unwrap();
                body.take(1);
                let code = body.take(size).to_vec();
                Record::Load {
                    pid,
                    tid,
                    vma,
                    address,
                    index,
                    name,
                    code,
                }
            }
            3 => Record::Close,
            _ => panic!("record {id}"),
        };
        assert!(body.0.is_empty(), "record size");
        records.push((stamp, record));
    }
    (pid, started, records)
}

fn ticking() -> impl Fn() -> u64 + Send + Sync + 'static {
    let next = AtomicU64::new(100);
    move || next.fetch_add(1, Ordering::Relaxed)
}

fn event(kind: CodeLifecycleKind) -> CodeLifecycleEvent {
    CodeLifecycleEvent {
        // SAFETY: this opaque diagnostic event is never registered or entered as code.
        unit: unsafe { CodeUnit::with_generation(0x7000_1000, 3, 9) },
        code: CompiledCode {
            host_start: 0x7000_1000,
            host_len: 3,
            guest_rip: 0x40,
            kind: crate::CompiledCodeKind::Region,
            guest: GuestUnit::region(&IrRegion {
                entry: 0x40,
                blocks: Vec::new(),
                has_loop: false,
            }),
        },
        kind,
    }
}

#[test]
fn header_load_and_close_have_the_specified_bytes() {
    let sink = Sink::default();
    let dump = Jitdump::new(sink.clone(), 0x1234, ticking()).unwrap();
    dump.record(event(CodeLifecycleKind::Publish));
    dump.record(event(CodeLifecycleKind::Retire));
    dump.record(event(CodeLifecycleKind::Release));
    drop(dump);
    let mut want: Vec<u8> = Vec::new();
    let w32 = |want: &mut Vec<u8>, words: &[u32]| {
        for word in words {
            want.extend(word.to_ne_bytes());
        }
    };
    let w64 = |want: &mut Vec<u8>, words: &[u64]| {
        for word in words {
            want.extend(word.to_ne_bytes());
        }
    };
    w32(&mut want, &[0x4a69_5444, 1, 40, ELF_MACHINE, 0, 0x1234]);
    w64(&mut want, &[100, 0]);
    // 16 + 8 + 32, the 15-byte name and its NUL, three zero code bytes.
    w32(&mut want, &[0, 56 + 16 + 3]);
    w64(&mut want, &[101]);
    w32(&mut want, &[0x1234, thread_id().unwrap_or(0x1234)]);
    w64(&mut want, &[0x7000_1000, 0x7000_1000, 3, 9]);
    want.extend(b"jit_region_0x40\0\0\0\0");
    w32(&mut want, &[3, 16]);
    w64(&mut want, &[102]);
    assert_eq!(*sink.bytes.lock().unwrap(), want);
}

/// A sink that fails or panics inside its third record, over a guest run on the
/// foreground and one on the background: the dump keeps the records before it and
/// the cut one, nothing follows, and neither compiles nor guest results notice.
#[test]
fn a_sink_failing_inside_a_record_ends_the_dump_and_nothing_else() {
    for full in [Full::Error, Full::Panic] {
        for background in [false, true] {
            // Two whole records (their code is zeros, so only lengths matter)
            // and 20 bytes of the third, from an unlimited run of one guest.
            let run = |limit| {
                let sink = Sink {
                    limit,
                    full,
                    ..Sink::default()
                };
                let dump = Arc::new(Jitdump::new(sink.clone(), 1, ticking()).unwrap());
                let observed = dump.clone();
                let published = Arc::new(AtomicU64::new(0));
                let count = published.clone();
                let jit = JitBackend::new();
                jit.set_code_lifecycle_observer(move |event| {
                    observed.record(event);
                    if event.kind == CodeLifecycleKind::Publish {
                        count.fetch_add(1, Ordering::SeqCst);
                    }
                });
                let mut vm = Vm::with_backend(VmConfig::flat(0x4000), Box::new(jit));
                vm.map(0, 0x4000, Prot::RWX, RegionKind::Ram).unwrap();
                if background {
                    vm.set_tier_up_after(Some(1));
                    vm.set_tier_up_background(true);
                }
                // Six blocks: inc rax; jmp +0, five times, and hlt.
                let mut code = [0x48, 0xff, 0xc0, 0xeb, 0].repeat(5);
                code.push(0xf4);
                vm.write_bytes(0x1000, &code).unwrap();
                let mut cpu = vm.new_vcpu();
                let deadline = Instant::now() + Duration::from_secs(20);
                loop {
                    cpu.set_reg(Reg::Rip, 0x1000);
                    cpu.set_reg(Reg::Rax, 0);
                    assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
                    assert_eq!(cpu.reg(Reg::Rax), 5);
                    // The observer is told of each unit: the panic is not its.
                    if published.load(Ordering::SeqCst) >= 6 {
                        break;
                    }
                    assert!(Instant::now() < deadline, "compiles stopped");
                }
                drop(cpu);
                // Joins the workers; the observer goes with deferred teardown.
                drop(vm);
                while Arc::strong_count(&dump) != 1 {
                    assert!(Instant::now() < deadline, "teardown stalled");
                    std::thread::sleep(Duration::from_millis(1));
                }
                let published = published.load(Ordering::SeqCst);
                let lost = dump.lost();
                drop(dump);
                let bytes = sink.bytes.lock().unwrap_or_else(|e| e.into_inner()).clone();
                (bytes, published, lost)
            };
            let (whole, published, lost) = run(None);
            let records = parse(&whole).2;
            assert_eq!((records.len() as u64, lost), (published + 1, 0));
            // Every record of the guest has at least its fixed part.
            let length =
                |at: usize| u32::from_ne_bytes(whole[at + 4..at + 8].try_into().unwrap()) as usize;
            let first = HEADER_LEN as usize;
            let second = first + length(first);
            let third = second + length(second);
            let (cut, published, lost) = run(Some(third + 20));
            // The close record is not lost code, and is not written either.
            assert_eq!(cut.len(), third + 20);
            assert!(published >= 6);
            // Background units may be published in another order and so differ in
            // length; whole records still precede one cut short.
            let mut at = first;
            let mut complete = 0;
            while at + 8 <= cut.len() {
                let len = u32::from_ne_bytes(cut[at + 4..at + 8].try_into().unwrap()) as usize;
                if at + len > cut.len() {
                    break;
                }
                at += len;
                complete += 1;
            }
            assert_eq!(parse(&cut[..at]).2.len(), complete);
            assert!(at < cut.len());
            assert_eq!(complete as u64 + lost, published);
        }
    }
    assert!(Jitdump::new(
        Sink {
            limit: Some(8),
            ..Sink::default()
        },
        1,
        ticking()
    )
    .is_err());
}

type Compile = Box<dyn Fn() + Send>;

/// A sink that compiles: on its own thread and, waiting for it, on another one.
/// Neither stalls, and the records it causes follow the one being written.
struct Compiling {
    inner: Sink,
    compile: Arc<Mutex<Option<Compile>>>,
}

impl Write for Compiling {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        // Half of the record first, so that an interleaved one would show.
        let half = buf.len().div_ceil(2);
        self.inner.write_all(&buf[..half])?;
        let compile = self.compile.lock().unwrap().take();
        if let Some(compile) = compile {
            compile();
        }
        Ok(half)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn block(vm: &Vm, at: u64) -> IrBlock {
    lift_block(vm.memory(), FetchAddr::flat(at), CpuMode::Long64).unwrap()
}

fn guest(blocks: u64) -> Vm {
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    for i in 0..blocks {
        // mov eax, i; jmp back to it.
        let mut code = vec![0xb8, i as u8, (i >> 8) as u8, 0, 0, 0xeb, 0xf9];
        // Lengths differ, so a reused extent is rarely one unit's again.
        code.splice(
            0..0,
            std::iter::repeat_n([0x48, 0xff, 0xc0], (i % 5) as usize).flatten(),
        );
        vm.write_bytes(0x1000 + 0x40 * i, &code).unwrap();
    }
    vm
}

#[test]
fn a_sink_that_compiles_neither_stalls_nor_tears_a_record() {
    let vm = guest(3);
    let blocks = Arc::new([0, 1, 2].map(|i| block(&vm, 0x1000 + 0x40 * i)));
    let (done, finished) = std::sync::mpsc::channel();
    let inner = Sink::default();
    let sink = inner.clone();
    std::thread::spawn(move || {
        let jit = Arc::new(JitBackend::new());
        let compile = Arc::new(Mutex::new(None::<Compile>));
        let dump = Jitdump::new(
            Compiling {
                inner: sink,
                compile: compile.clone(),
            },
            1,
            ticking(),
        )
        .unwrap();
        jit.set_code_lifecycle_observer(move |event| dump.record(event));
        let (backend, sources) = (jit.clone(), blocks.clone());
        *compile.lock().unwrap() = Some(Box::new(move || {
            backend.materialize(&sources[1], MemConsistency::Fast, None, 0);
            let (backend, sources) = (backend.clone(), sources.clone());
            std::thread::spawn(move || {
                backend.materialize(&sources[2], MemConsistency::Fast, None, 0);
            })
            .join()
            .unwrap();
        }));
        jit.materialize(&blocks[0], MemConsistency::Fast, None, 0);
        drop(jit);
        done.send(()).unwrap();
    });
    finished
        .recv_timeout(Duration::from_secs(20))
        .expect("a compiling sink stalled");
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let bytes = inner.bytes.lock().unwrap().clone();
        if bytes[bytes.len() - 16..][..8] == [3u32.to_ne_bytes(), 16u32.to_ne_bytes()].concat()[..]
        {
            let names: Vec<_> = parse(&bytes)
                .2
                .into_iter()
                .filter_map(|(_, record)| match record {
                    Record::Load { name, .. } => Some(name),
                    Record::Close => None,
                })
                .collect();
            assert_eq!(names, ["jit_0x1000", "jit_0x1040", "jit_0x1080"]);
            return;
        }
        assert!(Instant::now() < deadline, "no close record");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A Publish callback that retires and collects its own unit, then compiles
/// another: the unit keeps its extent until the callback returns.
#[test]
fn a_unit_discarded_in_its_publish_callback_keeps_its_bytes() {
    let vm = guest(2);
    let (ir, replacement) = (block(&vm, 0x1000), block(&vm, 0x1040));
    let jit = Arc::new(JitBackend::new());
    let shared = jit.shared.clone();
    let weak = Arc::downgrade(&jit);
    let sink = Sink::default();
    let dump = Jitdump::new(sink.clone(), 1, ticking())
        .unwrap()
        .with_code_bytes();
    let seen = Arc::new(Mutex::new((Vec::new(), None)));
    let observed = seen.clone();
    let once = AtomicBool::new(true);
    jit.set_code_lifecycle_observer(move |event| {
        observed.lock().unwrap().0.push((event.unit, event.kind));
        if event.kind != CodeLifecycleKind::Publish || !once.swap(false, Ordering::SeqCst) {
            return;
        }
        let before = published_code(event.unit).expect("this thread's callback");
        let backend = weak.upgrade().unwrap();
        backend
            .code_lifetime()
            .unwrap()
            .discard(&CachedBlock::Compiled {
                entry: event.unit.entry(),
            });
        assert_eq!(backend.collect_retired_metadata(), 0);
        let CachedBlock::Compiled { entry } =
            backend.materialize(&replacement, MemConsistency::Fast, None, 0)
        else {
            panic!("replacement");
        };
        assert_ne!(entry.address() as usize, event.unit.host_start());
        // A changed event, and another thread, get no bytes.
        // SAFETY: this deliberately forged diagnostic identity is never registered
        // or entered; published_code must reject it.
        let moved = unsafe {
            CodeUnit::with_generation(
                entry.address() as usize,
                event.unit.host_len(),
                event.unit.generation(),
            )
        };
        assert_eq!(published_code(moved), None);
        std::thread::spawn(move || assert_eq!(published_code(event.unit), None))
            .join()
            .unwrap();
        dump.record(event);
        observed.lock().unwrap().1 = Some((event.unit, before));
    });
    jit.materialize(&ir, MemConsistency::Fast, None, 0);
    let (unit, before) = seen.lock().unwrap().1.take().unwrap();
    // Nothing is held any more: the unit is released, after its callback.
    let deadline = Instant::now() + Duration::from_secs(10);
    while !shared.lifetime.retired_units().is_empty() {
        assert!(Instant::now() < deadline, "the hold outlived the callback");
        std::thread::sleep(Duration::from_millis(1));
    }
    let phases: Vec<_> = seen
        .lock()
        .unwrap()
        .0
        .iter()
        .filter(|(of, _)| *of == unit)
        .map(|(_, kind)| *kind)
        .collect();
    assert_eq!(
        phases,
        [
            CodeLifecycleKind::Publish,
            CodeLifecycleKind::Retire,
            CodeLifecycleKind::Release
        ]
    );
    assert_eq!(published_code(unit), None);
    let bytes = sink.bytes.lock().unwrap().clone();
    let Record::Load { code, .. } = &parse(&bytes).2[0].1 else {
        panic!("a load record");
    };
    assert_eq!(*code, before);
}

/// Four compile workers publish while other threads retire every unit they see
/// and collect: no unit leaves its Publish callback's hands, and each record has
/// its own unit's bytes.
#[test]
fn units_retired_by_other_threads_keep_their_bytes_while_published() {
    const UNITS: u64 = 128;
    const ROUNDS: u64 = 3;
    let vm = guest(UNITS);
    let blocks: Vec<_> = (0..UNITS)
        .map(|i| Arc::new(block(&vm, 0x1000 + 0x40 * i)))
        .collect();
    let jit = Arc::new(JitBackend::new().with_compile_workers(4));
    let shared = jit.shared.clone();
    let sink = Sink::default();
    let dump = Jitdump::new(sink.clone(), 1, monotonic_ns)
        .unwrap()
        .with_code_bytes();
    #[derive(Default)]
    struct Seen {
        inside: HashSet<u64>,
        code: HashMap<u64, Vec<u8>>,
        released: u64,
        discarded_inside: u64,
    }
    let seen = Arc::new(Mutex::new(Seen::default()));
    let (observed, domain) = (seen.clone(), shared.lifetime.clone());
    jit.set_code_lifecycle_observer(move |event| {
        let generation = event.unit.generation();
        match event.kind {
            CodeLifecycleKind::Publish => {
                observed.lock().unwrap().inside.insert(generation);
                let before = published_code(event.unit).unwrap();
                // Long enough for the hostile threads and the collector to act.
                let deadline = Instant::now() + Duration::from_millis(3);
                let mut discarded = false;
                while Instant::now() < deadline {
                    discarded |= domain.unit_at(event.unit.host_start()) != Some(event.unit);
                    assert_eq!(published_code(event.unit).unwrap(), before);
                    std::thread::yield_now();
                }
                dump.record(event);
                let mut seen = observed.lock().unwrap();
                seen.discarded_inside += u64::from(discarded);
                seen.code.insert(generation, before);
                seen.inside.remove(&generation);
            }
            kind => {
                let mut seen = observed.lock().unwrap();
                assert!(
                    !seen.inside.contains(&generation),
                    "{kind:?} inside Publish"
                );
                assert!(
                    seen.code.contains_key(&generation),
                    "{kind:?} before Publish"
                );
                seen.released += u64::from(kind == CodeLifecycleKind::Release);
            }
        }
    });
    let stop = Arc::new(AtomicBool::new(false));
    let hostile: Vec<_> = (0..2)
        .map(|_| {
            let (backend, stop) = (jit.clone(), stop.clone());
            std::thread::spawn(move || {
                let domain = backend.code_lifetime().unwrap();
                while !stop.load(Ordering::Acquire) {
                    for unit in domain.live_units() {
                        domain.discard(&CachedBlock::Compiled {
                            entry: unit.entry(),
                        });
                    }
                    backend.collect_retired_metadata();
                    std::thread::yield_now();
                }
            })
        })
        .collect();
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut completed = 0;
    for epoch in 0..ROUNDS * UNITS {
        let ir = &blocks[(epoch % UNITS) as usize];
        let request = || TierUpRequest {
            machine_config: None,
            precise_split_stores: false,
            mxcsr_mode: 0,
            pc: ir.guest_start,
            guest: GuestUnit::block(ir),
            unit: TierUpUnit::Block(ir.clone()),
            consistency: MemConsistency::Fast,
            mmio: None,
            guest_base: 0,
            spans: vec![(ir.guest_start, ir.guest_len)],
            epoch,
        };
        while jit.tier_up_async(request()) != TierUpSubmit::Queued {
            completed += jit.tier_up_finished().len() as u64;
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    while completed < ROUNDS * UNITS {
        completed += jit.tier_up_finished().len() as u64;
        assert!(Instant::now() < deadline, "workers stalled at {completed}");
        std::thread::sleep(Duration::from_millis(1));
    }
    while !shared.lifetime.retired_units().is_empty() || !shared.lifetime.live_units().is_empty() {
        assert!(Instant::now() < deadline, "reclamation stalled");
        std::thread::sleep(Duration::from_millis(1));
    }
    stop.store(true, Ordering::Release);
    for thread in hostile {
        thread.join().unwrap();
    }
    let seen = seen.lock().unwrap();
    assert_eq!(seen.released, ROUNDS * UNITS);
    assert!(
        seen.discarded_inside > 0,
        "no unit was retired while published"
    );
    let bytes = sink.bytes.lock().unwrap().clone();
    let records = parse(&bytes).2;
    assert_eq!(records.len() as u64, ROUNDS * UNITS);
    let mut addresses = HashSet::new();
    let mut reused = false;
    for (_, record) in records {
        let Record::Load {
            index,
            address,
            code,
            ..
        } = record
        else {
            panic!("a load record");
        };
        assert_eq!(code, seen.code[&index]);
        reused |= !addresses.insert(address);
    }
    assert!(reused, "storage was reused during the run");
}

fn wait_reclaimed(shared: &Shared) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !shared.lifetime.retired_units().is_empty() || !shared.lifetime.live_units().is_empty() {
        assert!(Instant::now() < deadline, "reclamation stalled");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A guest whose code is replaced between runs, with a dump fed by the lifecycle
/// observer. Returns the dump, the observed events and each Publish's host code.
#[allow(clippy::type_complexity)]
fn churn(copy: bool) -> (Vec<u8>, Vec<CodeLifecycleEvent>, Vec<Vec<u8>>) {
    let jit = JitBackend::new();
    let shared = jit.shared.clone();
    let sink = Sink::default();
    let mut dump = Jitdump::new(sink.clone(), std::process::id(), monotonic_ns).unwrap();
    if copy {
        dump = dump.with_code_bytes();
    }
    let seen = Arc::new(Mutex::new((Vec::new(), Vec::new())));
    let observed = seen.clone();
    jit.set_code_lifecycle_observer(move |event| {
        dump.record(event);
        let mut seen = observed.lock().unwrap();
        seen.0.push(event);
        if event.kind == CodeLifecycleKind::Publish {
            // SAFETY: a Publish event's range is mapped until the callback returns.
            seen.1.push(
                unsafe {
                    std::slice::from_raw_parts(
                        event.unit.host_start() as *const u8,
                        event.unit.host_len() as usize,
                    )
                }
                .to_vec(),
            );
        }
    });
    let mut vm = Vm::with_backend(VmConfig::flat(0x4000), Box::new(jit));
    vm.map(0, 0x4000, Prot::RWX, RegionKind::Ram).unwrap();
    for round in 0..8u8 {
        // Two units (mov eax, round; jmp +0 / hlt), then unmap them.
        vm.write_bytes(0x1000, &[0xb8, round, 0, 0, 0, 0xeb, 0, 0xf4])
            .unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, 0x1000);
        assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
        assert_eq!(cpu.reg(Reg::Rax), u64::from(round));
        drop(cpu);
        vm.unmap(0, 0x4000).unwrap();
        vm.map(0, 0x4000, Prot::RWX, RegionKind::Ram).unwrap();
        // The writer holds no code: the units are released while it records.
        wait_reclaimed(&shared);
        assert_eq!(shared.memory.snapshot().code_bytes_used, 0);
    }
    assert!(!shared
        .retain_observed_code
        .load(std::sync::atomic::Ordering::Acquire));
    drop(vm);
    // The observer, and the dump with it, goes with the backend.
    let deadline = Instant::now() + Duration::from_secs(10);
    let weak = Arc::downgrade(&shared);
    drop(shared);
    while weak.strong_count() != 0 {
        assert!(Instant::now() < deadline, "backend teardown stalled");
        std::thread::sleep(Duration::from_millis(1));
    }
    let bytes = sink.bytes.lock().unwrap().clone();
    let (events, codes) = std::mem::take(&mut *seen.lock().unwrap());
    (bytes, events, codes)
}

fn check_churn(copy: bool) {
    let (bytes, events, codes) = churn(copy);
    let (pid, started, mut records) = parse(&bytes);
    assert_eq!(pid, std::process::id());
    let mut last = started;
    for (stamp, _) in &records {
        assert!(*stamp >= last, "timestamps follow the file's order");
        last = *stamp;
    }
    assert!(last <= monotonic_ns());
    assert_eq!(records.pop().map(|(_, record)| record), Some(Record::Close));
    let count = |kind| events.iter().filter(|event| event.kind == kind).count();
    let published: Vec<_> = events
        .iter()
        .filter(|event| event.kind == CodeLifecycleKind::Publish)
        .collect();
    assert!(published.len() >= 8);
    assert_eq!(count(CodeLifecycleKind::Release), published.len());
    assert_eq!(records.len(), published.len());
    for (((_, record), event), code) in records.iter().zip(&published).zip(&codes) {
        let Record::Load {
            pid,
            tid,
            vma,
            address,
            index,
            name,
            code: body,
        } = record
        else {
            panic!("a load record");
        };
        assert_eq!(*pid, std::process::id());
        // Foreground compiles run on this thread.
        assert_eq!(*tid, thread_id().unwrap_or(*pid));
        assert_eq!(
            (*vma, *address, *index),
            (
                event.unit.host_start() as u64,
                event.unit.host_start() as u64,
                event.unit.generation()
            )
        );
        assert_eq!(*name, event.code.guest.symbol());
        assert_eq!(*name, format!("jit_0x{:x}", event.code.guest_rip));
        if copy {
            assert_eq!(body, code);
            assert!(body.iter().any(|&byte| byte != 0));
        } else {
            assert_eq!(*body, vec![0; event.unit.host_len() as usize]);
        }
    }
    // Released storage was used again, under another code index.
    assert!(published
        .iter()
        .enumerate()
        .any(|(i, a)| published[..i]
            .iter()
            .any(|b| a.unit.host_start() == b.unit.host_start()
                && a.unit.generation() != b.unit.generation())));
}

#[test]
fn a_dump_matches_the_published_units_and_never_pins_their_code() {
    check_churn(false);
}

#[test]
fn an_opted_in_dump_carries_the_code_bytes() {
    check_churn(true);
}
