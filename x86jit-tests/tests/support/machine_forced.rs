//! Decision-34 §10 (J5d): run a real-mode witness file with compiled Machine
//! blocks. Under `X86JIT_TEST_MACHINE_JIT=forced` or `=delayed:K` (the
//! test-only modes `Vm` reads from the environment) the witness's backend is
//! wrapped: Machine blocks compile on the Cranelift backend, and an
//! application compile still reaches the witness's own backend (which may
//! refuse it). Unset, the witness keeps the backend it names.
//!
//! With `X86JIT_TEST_MACHINE_COVERAGE` naming a file, every wrapped backend
//! appends one line when it drops: the test's name and the Machine units it
//! compiled, so a forced run of a file shows which witnesses ran compiled.
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use x86jit_core::{Backend, CachedBlock, CompiledPtr, IrBlock, MemConsistency};

/// Whether the environment selects a compiling Machine mode.
pub fn compiling() -> bool {
    std::env::var("X86JIT_TEST_MACHINE_JIT")
        .is_ok_and(|mode| mode == "forced" || mode.starts_with("delayed"))
}

/// `fallback` unless a compiling Machine mode is selected, then `fallback`
/// with Machine compilation on the Cranelift backend.
pub fn backend(fallback: Box<dyn Backend>) -> Box<dyn Backend> {
    if compiling() {
        Box::new(MachineOnly {
            application: fallback,
            jit: x86jit_cranelift::JitBackend::new(),
            compiled: AtomicU64::new(0),
        })
    } else {
        fallback
    }
}

struct MachineOnly {
    application: Box<dyn Backend>,
    jit: x86jit_cranelift::JitBackend,
    compiled: AtomicU64,
}

// SAFETY: returned code and lifetime operations obey the Backend contract; interpreter-only paths return no code.

unsafe impl Backend for MachineOnly {
    fn materialize(
        &self,
        ir: &IrBlock,
        consistency: MemConsistency,
        mmio: Option<(u64, u64)>,
        guest_base: u64,
    ) -> CachedBlock {
        self.application
            .materialize(ir, consistency, mmio, guest_base)
    }
    fn code_space_exhausted(&self) -> bool {
        self.jit.code_space_exhausted()
    }
    fn register_dispatch_word(&self, word: &Arc<AtomicU64>) {
        self.jit.register_dispatch_word(word);
    }
    fn invalidate_links(&self) {
        self.jit.invalidate_links();
    }
    fn code_lifetime(&self) -> Option<Arc<x86jit_core::code_lifetime::CodeLifetime>> {
        self.jit.code_lifetime()
    }
    fn shutdown(&mut self) -> Result<x86jit_core::ShutdownReport, x86jit_core::ShutdownError> {
        self.jit.shutdown()
    }
    fn compiles_machine(&self) -> bool {
        self.jit.compiles_machine()
    }
    fn materialize_machine(
        &self,
        ir: &IrBlock,
        consistency: MemConsistency,
        access_config: u64,
        guest: x86jit_core::GuestUnit,
    ) -> Option<CompiledPtr> {
        assert_eq!(guest.context, ir.legacy_context);
        assert_eq!(
            (guest.decode_ip, guest.guest_len, guest.instructions),
            (ir.guest_start, ir.guest_len, ir.icount)
        );
        let unit = self
            .jit
            .materialize_machine(ir, consistency, access_config, guest);
        self.compiled
            .fetch_add(u64::from(unit.is_some()), Ordering::Relaxed);
        unit
    }
}

impl Drop for MachineOnly {
    fn drop(&mut self) {
        let Ok(path) = std::env::var("X86JIT_TEST_MACHINE_COVERAGE") else {
            return;
        };
        let name = std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_string();
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(file, "{name} {}", self.compiled.load(Ordering::Relaxed));
        }
    }
}
