//! Host memory-model qualification (§8.2.3).
//!
//! [`run_suite`] accepts a fresh-VM factory, runs at most four guest threads at
//! once, and returns counts rather than assuming a host implements TSO. An
//! embedder must reject a host-TSO declaration if any row's [`Counts::violates_tso`]
//! is true. Zero observations are statistical evidence, not a proof.
//!
//! The factory receives the required flat backing size and consistency tier;
//! return an empty VM with that config and the backend/policy being qualified.
//! For example, `run_suite(Vm::new, 1_000)` qualifies the interpreter. For a JIT,
//! use `|config| Vm::with_backend(config, Box::new(JitBackend::new()))`.
//! All guest accesses are aligned, ordinary write-back RAM. Results are read
//! from guest memory after joining every worker; 2+2W checks final memory.

use iced_x86::code_asm::*;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};
use x86jit_core::{Exit, MemConsistency, Prot, Reg, RegionKind, Vcpu, Vm, VmConfig};

const CODE: u64 = 0x1000;
const READY: u64 = 0x8000;
const WARM: u64 = 0x10000;
const DATA: u64 = 0x20000;
const STRIDE: u64 = 1024;
const Y: i32 = 128;
const RESULT: i32 = 640;

/// Litmus shapes and the ordering rule each witnesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Both loads read zero: allowed by SDM Vol 3A §11.2.3.4.
    Sb,
    /// Both loads read zero: forbidden by SDM Vol 3A §11.2.5 (MFENCE).
    SbMfence,
    /// Both loads read zero: forbidden by SDM Vol 3A §11.2.3.9.
    SbXchg,
    /// Both loads read zero: forbidden by SDM Vol 3A §11.2.3.9.
    SbLockAdd,
    /// Flag=1, data=0: forbidden by SDM Vol 3A §11.2.3.2.
    Mp,
    /// Both loads read one: forbidden by SDM Vol 3A §11.2.3.3.
    Lb,
    /// Final x=1, y=2: forbidden by store order, SDM Vol 3A §11.2.3.2.
    TwoPlusTwoW,
    /// Opposite reader orders: forbidden by SDM Vol 3A §11.2.3.7.
    Iriw,
}

impl Shape {
    pub const ALL: [Self; 8] = [
        Self::Sb,
        Self::SbMfence,
        Self::SbXchg,
        Self::SbLockAdd,
        Self::Mp,
        Self::Lb,
        Self::TwoPlusTwoW,
        Self::Iriw,
    ];

    pub fn threads(self) -> usize {
        if self == Self::Iriw {
            4
        } else {
            2
        }
    }

    /// Whether this tier promises to exclude the shape's relaxed outcome.
    pub fn forbidden(self, tier: MemConsistency) -> bool {
        match self {
            Self::Sb => false,
            Self::SbMfence | Self::SbXchg | Self::SbLockAdd => true,
            _ => tier != MemConsistency::Fast,
        }
    }
}

/// A measured backend/tier/shape cell. Elapsed time includes setup and warm-up.
#[derive(Clone, Debug)]
pub struct Counts {
    pub shape: Shape,
    pub tier: MemConsistency,
    pub trials: u64,
    pub relaxed: u64,
    pub elapsed: Duration,
    /// Cache witnesses let callers check that a JIT did not silently interpret.
    pub compiled_entries: u64,
    pub regions: u64,
    /// Degraded source publication can mask reorders by fencing every store.
    pub source_barrier_mode: x86jit_core::SourceBarrierMode,
    pub uncached_executions: u64,
}

impl Counts {
    /// Strict qualification; no expected-failure exceptions are applied here.
    pub fn violates(&self) -> bool {
        self.shape.forbidden(self.tier) && self.relaxed != 0
    }

    /// Whether this outcome contradicts x86-TSO, even in Fast. Host-TSO
    /// qualification must check this too: Fast's weaker policy is not permission
    /// for a host declared TSO to reorder MP/LB/2+2W/IRIW.
    pub fn violates_tso(&self) -> bool {
        self.shape != Shape::Sb && self.relaxed != 0
    }
}

fn program(shape: Shape, id: usize) -> Vec<u8> {
    let mut a = CodeAssembler::new(64).unwrap();
    let mut top = a.create_label();
    let mut body = a.create_label();
    a.set_label(&mut top).unwrap();
    // Warm-up bypasses the rendezvous and uses a separate data array. All hot
    // blocks/regions are compiled before the measured workers start together.
    a.test(r12, r12).unwrap();
    a.jz(body).unwrap();
    a.mov(qword_ptr(READY + id as u64 * 128), r14).unwrap();
    for other in 0..shape.threads() {
        if other == id {
            continue;
        }
        let mut spin = a.create_label();
        a.set_label(&mut spin).unwrap();
        a.mov(rax, qword_ptr(READY + other as u64 * 128)).unwrap();
        a.cmp(rax, r14).unwrap();
        a.jb(spin).unwrap();
    }
    a.set_label(&mut body).unwrap();
    let (own, peer) = if id == 0 { (0, Y) } else { (Y, 0) };
    match shape {
        Shape::Sb | Shape::SbMfence | Shape::SbXchg | Shape::SbLockAdd => {
            a.mov(qword_ptr(rdi + own), 1).unwrap();
            match shape {
                Shape::SbMfence => a.mfence().unwrap(),
                Shape::SbXchg => {
                    a.mov(eax, 1).unwrap();
                    a.xchg(qword_ptr(rdi + 256 + id as i32 * 128), rax).unwrap();
                }
                Shape::SbLockAdd => a
                    .lock()
                    .add(qword_ptr(rdi + 256 + id as i32 * 128), 1)
                    .unwrap(),
                _ => {}
            }
            a.mov(r8, qword_ptr(rdi + peer)).unwrap();
        }
        Shape::Mp if id == 0 => {
            a.mov(qword_ptr(rdi), 1).unwrap();
            a.mov(qword_ptr(rdi + Y), 1).unwrap();
        }
        Shape::Mp => {
            a.mov(r8, qword_ptr(rdi + Y)).unwrap();
            a.mov(r9, qword_ptr(rdi)).unwrap();
        }
        Shape::Lb => {
            a.mov(r8, qword_ptr(rdi + peer)).unwrap();
            a.mov(qword_ptr(rdi + own), 1).unwrap();
        }
        Shape::TwoPlusTwoW => {
            // P0: x=1; y=1. P1: y=2; x=2. x=1,y=2 closes a cycle
            // if both store pairs retain program order (§11.2.3.2).
            a.mov(qword_ptr(rdi + own), id as i32 + 1).unwrap();
            a.mov(qword_ptr(rdi + peer), id as i32 + 1).unwrap();
        }
        Shape::Iriw if id < 2 => a.mov(qword_ptr(rdi + id as i32 * Y), 1).unwrap(),
        Shape::Iriw => {
            let first = if id == 2 { 0 } else { Y };
            a.mov(r8, qword_ptr(rdi + first)).unwrap();
            a.mov(r9, qword_ptr(rdi + Y - first)).unwrap();
        }
    }
    a.mov(qword_ptr(rdi + RESULT + id as i32 * 16), r8).unwrap();
    a.mov(qword_ptr(rdi + RESULT + id as i32 * 16 + 8), r9)
        .unwrap();
    a.add(rdi, STRIDE as i32).unwrap();
    a.inc(r14).unwrap();
    a.dec(rcx).unwrap();
    a.jnz(top).unwrap();
    a.hlt().unwrap();
    a.assemble(CODE + id as u64 * 0x1000).unwrap()
}

fn cpu(vm: &Vm, id: usize, base: u64, trials: u64, measured: bool) -> Vcpu {
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE + id as u64 * 0x1000);
    cpu.set_reg(Reg::Rdi, base);
    cpu.set_reg(Reg::Rcx, trials);
    cpu.set_reg(Reg::R14, 1);
    cpu.set_reg(Reg::R12, u64::from(measured));
    cpu
}

fn finish(vm: &Vm, cpu: &mut Vcpu, deadline: Instant) -> Result<(), String> {
    loop {
        match cpu.run(vm, Some(10_000)) {
            Exit::Hlt => return Ok(()),
            Exit::BudgetExhausted if Instant::now() < deadline => {}
            other => {
                return Err(format!(
                    "litmus stalled/exited at {:#x}: {other:?}",
                    cpu.reg(Reg::Rip)
                ))
            }
        }
    }
}

fn race(vm: &Arc<Vm>, shape: Shape, base: u64, trials: u64) -> Result<(), String> {
    let start = Barrier::new(shape.threads());
    std::thread::scope(|s| {
        let mut workers = Vec::new();
        for id in 0..shape.threads() {
            let start = &start;
            workers.push(s.spawn(move || {
                let mut cpu = cpu(vm, id, base, trials, true);
                start.wait();
                finish(vm, &mut cpu, Instant::now() + Duration::from_secs(30))
            }));
        }
        for worker in workers {
            worker
                .join()
                .map_err(|_| "litmus worker panicked".to_string())??;
        }
        Ok::<_, String>(())
    })
}

/// Run one cell with `trials` independent, initially zeroed guest-memory cells.
/// No worker reset or dispatcher round-trip is required between trials. Before
/// each trial, guests publish a monotonically increasing arrival number and
/// wait for all peers. Synchronization precedes the measured operations; there
/// is none between the operations whose ordering is being tested.
///
/// Each worker has a 30-second deadline, checked at bounded guest block budgets.
/// Errors include unexpected guest exits and stalled rendezvous points.
pub fn run_shape(
    mut factory: impl FnMut(VmConfig) -> Vm,
    tier: MemConsistency,
    shape: Shape,
    trials: u64,
) -> Result<Counts, String> {
    if trials == 0 || trials > 1_000_000 {
        return Err("trials must be in 1..=1_000_000".into());
    }
    let started = Instant::now();
    let size = DATA + trials * STRIDE;
    let mut config = VmConfig::flat(size);
    config.consistency = tier;
    let mut vm = factory(config);
    vm.map(0, size as usize, Prot::RW, RegionKind::Ram)
        .map_err(|e| format!("{e:?}"))?;
    for id in 0..shape.threads() {
        vm.write_bytes(CODE + id as u64 * 0x1000, &program(shape, id))
            .map_err(|e| format!("{e:?}"))?;
    }
    for id in 0..shape.threads() {
        finish(
            &vm,
            &mut cpu(&vm, id, WARM, 16, false),
            Instant::now() + Duration::from_secs(30),
        )?;
    }
    let vm = Arc::new(vm);
    // Exercise the rendezvous paths too, so no first-time interpreter dispatch
    // or compilation lands inside the measured wavefront.
    race(&vm, shape, WARM, 32)?;
    for id in 0..shape.threads() {
        vm.memory().write(READY + id as u64 * 128, 0, 8).unwrap();
    }
    race(&vm, shape, DATA, trials)?;
    let mut relaxed = 0;
    for i in 0..trials {
        let base = DATA + i * STRIDE;
        let read = |offset: u64| vm.memory().read(base + offset, 8).unwrap();
        let r = |id: u64, reg: u64| read(RESULT as u64 + id * 16 + reg * 8);
        let observed = match shape {
            Shape::Sb | Shape::SbMfence | Shape::SbXchg | Shape::SbLockAdd => {
                r(0, 0) == 0 && r(1, 0) == 0
            }
            Shape::Mp => r(1, 0) == 1 && r(1, 1) == 0,
            Shape::Lb => r(0, 0) == 1 && r(1, 0) == 1,
            Shape::TwoPlusTwoW => read(0) == 1 && read(Y as u64) == 2,
            Shape::Iriw => r(2, 0) == 1 && r(2, 1) == 0 && r(3, 0) == 1 && r(3, 1) == 0,
        };
        relaxed += u64::from(observed);
    }
    let cache = vm.cache_stats();
    let memory = vm.memory_stats();
    Ok(Counts {
        shape,
        tier,
        trials,
        relaxed,
        elapsed: started.elapsed(),
        compiled_entries: cache.compiled_entries + cache.region_entries,
        regions: cache.regions,
        source_barrier_mode: memory.source_barrier_mode,
        uncached_executions: memory.source_barrier_uncached_executions,
    })
}

/// Qualify all eight shapes under all three tiers using the supplied backend.
/// Callers can print each row's elapsed time and relaxed count, and must inspect
/// [`Counts::violates_tso`] before accepting a host-TSO declaration.
pub fn run_suite(
    mut factory: impl FnMut(VmConfig) -> Vm,
    trials: u64,
) -> Result<Vec<Counts>, String> {
    let mut rows = Vec::new();
    for tier in [
        MemConsistency::Fast,
        MemConsistency::AcqRel,
        MemConsistency::FullTso,
    ] {
        for shape in Shape::ALL {
            rows.push(run_shape(&mut factory, tier, shape, trials)?);
        }
    }
    Ok(rows)
}
