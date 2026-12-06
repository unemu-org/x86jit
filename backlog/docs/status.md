---
id: doc-9
title: 'Status'
type: guide
created_date: '2026-07-06 11:25'
---

# Status

> **The Linux userland moved out (2026-08-04).** The syscall shim, process model,
> OCI/ELF runner and the whole-program test ladder now live in a separate project,
> `unemulinux`, which embeds this library.
> Passages below describing `x86jit-linux`, `x86jit-cli`, or running busybox/sqlite/
> CPython/Go describe work that happened in this repository's history and now lives
> there. What stays here is the recompiler: core, the Cranelift backend, the ELF
> loader helpers, and the ISA-level test and bench harnesses.

Snapshot of what works, what's in flight, what's broken, keyed to the milestones in spec.md §12. **Not the roadmap** — the roadmap lives in beads (`bd ready`, `bd list --type epic`).

Update this when a milestone advances, a feature lands, or something breaks. Stale status is worse than no status.

## Works

- **386/486 virtual-8086 Machine execution.** Public canonical VM=1 entry,
  IRETD/task entry, protected IDT/task exit and return, live I/O bitmap and paging
  work on I80386 and both 486 entries. The census, sources, checkpoint and cache
  witnesses are in [v86.md §11](design/v86.md#11-step-5-census-and-boundary-acceptance).
  No unexplained fault, refusal, unknown instruction or panic was found. Typed
  boundaries remain for 16-bit V86 interrupt/trap gates and invalid VM contexts;
  V86 task images require 32-bit TSSs. Both 486 entries retain the AM+AC refusal
  and internal-only numeric routing, including with NE=0. These limitations and
  later VME facilities are listed in [deferred.md](deferred.md).

- **M0 — Skeleton (complete).** Cargo workspace with four crates builds clean. Public API types defined across `state`/`memory`/`ir`/`exit`/`cache`/`vm`/`lift`. Dispatcher `run()` loop wired (§9.2). Nix flake devShell verified (toolchain + nextest).
  - Register numbering centralized: `Reg::gpr_index` + `iced_gpr_index` map to `gpr[]` in x86 encoding order, one place (§3.1). `Vcpu::set_reg`/`reg` route through it (rip/fs_base/gs_base handled).
  - `Memory` Flat model live: `map` (tags region prot/kind + bounds/overlap check, no allocation), `write_bytes`/`read_bytes` (mapped-checked), `unmap`.
  - `disasm` module: iced `Decoder` + AT&T `GasFormatter` decode-and-print loop (inspection only, no lift/exec).
  - Acceptance (M0-T10) green: hand-assembled corpus decodes identically to `objdump -d`. 25 tests pass.
- **Spec v0.4 audit applied.** The scaffold reflects the design-class fixes from the implementation audit: guest RAM is interior-mutable (`Memory::write(&self)`, `UnsafeCell` + `unsafe impl Sync`); backend is injected (`Vm::with_backend(Box<dyn Backend>)`, `InterpreterBackend` in core, `JitBackend` stub in cranelift); IR uses `FlagMask` + `Adc`/`Sbb`/`GetCond`; `Exit::Exception` added. See spec.md changelog 0.3→0.4 and §16.

## M1 — IR + interpreter + differential harness (complete)

- The pure-Rust execution vertical, unit-tested end to end and matched against Unicorn:
  - Operand lowering (`lift.rs`): single `effective_address` (base+index*scale+disp, RIP-relative via iced, FS/GS segment base), `lower_read`/`lower_write_target`, RMW computes the address once. `CpuMode` seam keeps the literal 64 out of the decoder.
  - `lift_block`: iced decode loop, `InsnStart` per instruction, block ends at control flow. Minimal set lifted: mov, add, sub, cmp, and/or/xor, test, push, pop, lea, jmp, jcc, call, ret, syscall, hlt, nop. High-byte regs (AH/BH/CH/DH) rejected rather than mis-lowered.
  - Interpreter (`interp.rs`): executes IR over a temps vector; Variant-A materialized flags for add/sub/logic; scalar `Memory::read`/`write`/`code_slice` (interior-mutable, bounds-checked). RIP-on-trap convention (faulting insn) and syscall/hlt (past insn), the same rule the JIT will follow. Instruction atomicity baked into push/pop/RMW ordering.
  - **Differential test harness (done, testing.md §2–§6, §11).** RON `TestVector`/`CpuSnapshot`/`MemChunk` (bytes as hex), the `Oracle` trait with `InterpreterOracle` (engine under test) and `UnicornOracle` (cross-platform truth), a precise `compare` with per-vector `dont_care_flags` masking, and a `capture` CLI (snippet → `.ron` via Unicorn). Starter corpus under `x86jit-tests/vectors/` (`flags/`, `zero_extend/`, `addressing/`). Unicorn is behind the `unicorn` cargo feature; it links the nixpkgs `libunicorn` via pkg-config (`dynamic_linkage`, no cmake) with `LIBCLANG_PATH` for the sys crate's bindgen.
  - **Extended instruction set (done).** `adc`/`sbb` (CF-in), `inc`/`dec` (keep CF), `neg`, `not`, `movzx`, `movsx`/`movsxd`, `cdqe`, `cqo`, `setcc`, `cmovcc` (branchless select, always-writes zero-extend). New IR ops `Sar`/`Sext`; `GetCond` drives setcc/cmov. Count-conditional shift flags are still deferred (no guest shift lifted yet — internal address shifts pass an empty flag mask).
  - **Inline builder (`builder.rs`, testing.md §6.2):** `Vector::asm(..).init(..).dont_care(..).assert_matches_unicorn()`; the differential suite routes through it.
  - **Acceptance green:** 20 differential snippets (`--features unicorn`) match Unicorn across the whole M1 set incl. adc/sbb chains, movzx/movsx, setcc, cmovcc; the 7-vector corpus replays on the interpreter with no Unicorn. Default lane 42 tests; unicorn lane 33.
  - **`NativeOracle` landed (task-130, `x86jit-tests/src/native.rs`):** a real-x86-host oracle — forks a child, loads the guest state, runs the snippet on the bare CPU, and captures the final registers in a `hlt`-`#GP` signal handler — wired into the fuzzer as `native_matches_interp`. Unlike Unicorn it decodes VEX/EVEX faithfully, so it's the only automatic check of BMI/AVX *semantics* against hardware. YMM/ZMM upper-half capture (via XSAVE) is the follow-up (task-135).

## M2 — First real program (complete)

- **Emulated code prints "hello world."** A freestanding (nolibc) static x86-64 ELF issuing raw `write`/`exit` runs end-to-end under the interpreter, proving the whole pipeline: loader → lift → dispatcher → interpreter → syscall shim.
  - `x86jit-elf`: static ELF64 loader over `goblin` — checks 64-bit/LE/x86-64, maps each `PT_LOAD` (`p_flags`→`Prot`) with `vm.map`+`vm.write_bytes`, returns `e_entry`. Plus `setup_stack` — builds the System V AMD64 initial stack (argc/argv/envp/auxv, 16-byte-aligned RSP) so a real `_start` finds what it expects.
  - Test-side `LinuxShim` (harness, testing.md §9): reacts to `Exit::Syscall` — `write` (fd 1/2 → captured stdout/stderr, returns count) and `exit`/`exit_group` (records code). `ScriptedSyscalls` fallback for determinism. The core still emulates no OS (§1).
  - Fixture `x86jit-tests/programs/hello_static.{s,elf}` — freestanding, linked at 0x400000, natively runnable (prints `hello`, exit 0). Deliberately NOT static-glibc (that needs SSE2 `memcpy`/`strlen` in `__libc_start_main` → M8).
  - Acceptance: two whole-program tests. `hello_static.elf` asserts stdout == `"hello\n"`, exit 0. `echo_argv.elf` reads `argv[1]`+`argc` off the stack (strlen loop), echoes the arg and exits with argc — proving `setup_stack` semantically (stdout == `"WORLD"`, exit 2), not just by memory inspection. No new instructions were needed (both stay within the M1 set).

## M3 — Translation cache (complete)

- The dispatcher already cloned the `CachedBlock` out of the cache (no lock held across execution — SMC-safe) and lifted on miss. M3 adds `hits()`/`misses()` counters (atomic, `Relaxed`) to `TranslationCache` and an acceptance test: a countdown loop lifts its 3 distinct blocks once each (misses == 3) and re-runs the loop body from the cache (hits grow one-for-one with iterations, misses stay flat). The cache key stays `u64`; the `BlockKey { guest_addr, mode }` seam is a comment only (§17.4).

## M4 — Cranelift JIT (complete)

- **A second backend now compiles IR blocks to host code and agrees with the interpreter on everything tested.** The interpreter is the oracle for the JIT (§8).
  - **ABI in the core** (`jit_abi`, shared contract §8.2.1-2): compiled-block signature `fn(*mut CpuState, *mut MemCtx) -> u64`; `CpuOffsets` measured from the `#[repr(C)]` layout (no `offset_of!` MSRV bump); result encoding (`0`=Continue, codes for Syscall/Hlt/Unmapped, fault data in `MemCtx`); `run_compiled` decodes it. `execute()`'s `Compiled` arm calls it.
  - **`x86jit-cranelift`** (`JitBackend` + `codegen`): `JITModule` owns the W^X executable arena (lives with the `Vm`); `materialize(&self)` compiles behind a `Mutex`. `codegen` translates the whole M1 IrOp set — reg read/write with sub-register zeroing, add/adc/sub/sbb/logic with flags computed to match the interpreter bit-for-bit, shifts/sext, `GetCond`, inlined `Load`/`Store` with a **bounds check** (out-of-range → `Exit::UnmappedMemory`, no host UB), and all control-flow terminators.
  - Injected via `Vm::with_backend(cfg, Box::new(JitBackend::new()))` — the core never names the JIT crate.
  - **Acceptance green (config matrix, T16):** JIT == interpreter on the assembled snippet suite (arith/flags/adc-sbb/extend/addressing/branches/setcc/cmov/stack/call-ret/OOB-trap), on the 7-vector corpus, and running both real programs (`hello`, `echo_argv` with argv) end-to-end on the JIT.
  - **Differential fuzzer (done, testing.md §7):** seed-deterministic SplitMix64 generator of random valid programs (arith/logic/adc-sbb/inc-dec/neg-not/mov/movzx-movsx/setcc/cmov/load-store at sizes 1/2/4/8, memory confined to a scratch region), delta-debugging shrinker, auto-save of any divergence to `vectors/found/`. Runs clean: 600 programs JIT-vs-interp (exact) and 300 Unicorn-vs-interp (AF masked) — zero divergence. Measured JIT speedup ≈1.8× on a hot loop (debug, no block chaining yet — M5 unlocks the real wins).
  - **JIT-side MMIO/Trap (T10, done):** the JIT bakes the guest's `Trap`-region window as a compile-time constant and defers a Trap-region access to the interpreter (`RET_MMIO_DEFER` → `interp::step_one`), which yields `Exit::MmioRead`/`MmioWrite` and resumes via `complete_mmio_read`/`complete_mmio_write`. Zero per-access cost when the VM has no Trap regions. `interp == JIT` for MMIO is covered by `smc::mmio_{read,write}_resumes_on_jit`.
  - **Still deferred:** a per-page permission bitmap for within-flat unmapped/`#PF` faithfulness (today the JIT bounds-checks the flat buffer — matches the interpreter for mapped and truly-out-of-range access, which is all the tests exercise).

## M5 — Performance: block chaining (done); lazy flags / superblocks pending

- **Block chaining (§12 M5): ~29× JIT speedup on a hot loop** (was ~1.8×). Compiled blocks resolve their direct successor through a per-edge link slot: on a filled slot the block returns `RET_CHAIN` with the next entry and the dispatcher's inner loop jumps straight there, skipping the cache lookup; a cold edge returns `RET_LINK` and the dispatcher fills the slot. Slots are stable `Box<u64>`s owned by the `JitBackend` (baked as constants into the code). Preemption preserved: the budget still ticks per block inside the chain loop, so a tight chained loop (even `jmp self`) yields `BudgetExhausted` (§9.2). Only direct `jmp`/`jcc` edges chain; indirect/ret/call fall back to a normal dispatch.
  - All three M5 axes green (testing.md §8): **correctness** — JIT == interpreter across the suite, the 7-vector corpus, both whole programs, and 600 fuzzed programs; **fires** — a `chained()` counter on the cache asserts the loop back-edge chains (>500 on a 1000-iter loop); **performance** — the ignored `jit_speedup` bench measures the ~29× win.
  - Tail-call chaining (compiled→compiled with no dispatcher touch) was considered but deferred: Cranelift 0.115's `Tail` callconv isn't C-ABI-compatible, so the link-slot + tight-loop design is the safe, portable choice. It already captures the dispatch-overhead win.

## Scalar instruction set (expanded, post-M5) + first real program

- Beyond the M1 set, the lift + interpreter + JIT now cover, all validated interp-vs-JIT and against Unicorn: **shifts** `shl`/`shr`/`sar` (count-conditional flags — closes the deferred M1 case), **rotates** `rol`/`ror` (CF/OF only, count-conditional), **`mul`/`imul`** (1/2/3-operand, widening via a `Mul` IR op; JIT uses umulhi/smulhi), **`div`/`idiv`** (a `Div` IR op; one shared `divide` routine handles the 128-bit case and overflow for both backends, the JIT calling it through a registered helper), **high-byte registers** (AH/BH/CH/DH — lowered as a shift-mask-merge in the lift, no new IR), **`bswap`**, and **`xchg`**. Divide errors raise **`#DE`** — a guest CPU exception surfaced as `Exit::Exception` (vector 0), RIP on the faulting instruction; new ABI code `RET_EXCEPTION`.
- **First real compiled program runs end-to-end.** A freestanding SHA-256 (`programs/sha256.{c,elf}`, gcc `-nostdlib -O2 -fno-tree-vectorize`) computes a 5000-iteration digest, verified **three ways — native == interpreter == JIT** (testing.md §12 macro oracle). It doubles as a realistic block-mix benchmark: the JIT is **~12× the interpreter** on it. This is the strongest integration signal so far: loader → lift → dispatcher → cache → chaining → both backends → syscall shim, on real code.
- **Perf (M5-T3): superblocks — opt-in.** `JitBackend::with_superblocks(caps)` compiles a **region** of guest blocks (a loop and its DAG body) into one Cranelift function, carrying the 16 GPRs + the fuel counter as SSA `Variable`s so a hot loop keeps its working set in host registers across iterations (flushed to `CpuState` at every exit/trap; helpers flush-before/reload-after). Built over T3a–f: a fuel block-budget in the compiled-block ABI (keeps the `Blocks(n)` oracle exact), `lift_region` (reverse-post-order DAG + loop formation), `translate_region` (real CFG with internal `brif`/`jump`, chain exits, per-block fuel gate), multi-span SMC, and loop-only formation. **A hot loop runs ~3× faster (SHA-256 18.1 → 6.3 ms warm, ~3× native).** Validated with regions forced on: the 600-program fuzz and the whole real-program suite (python/sqlite/lua/busybox/gzip/djpeg/glibc/threading/SMC) match the interpreter exactly. Kept **opt-in** (default `JitBackend::new()` stays single-block): the region compile is heavier and only pays off for hot-loop-bound long-running guests — default-on regresses CPython 90 s → 280 s. Hotness-gated tier-up is the path to a safe default.
- **Perf (M5-T2): compile-time lazy flags + a GPR value cache.** A backward liveness pass in `lift_block` narrows each ALU op's `set_flags` to the flags actually live (a flag overwritten before any read is dead), and since the backends gate the flag *store* by the mask, Cranelift's DCE drops the dead flag computation (parity, AF nibble-carry, OF). The JIT also caches each GPR's value per block (write-through → no trap-flush; invalidated after cpuid/x87/string helpers), killing register reloads Cranelift can't forward across guest-memory stores. Together the SHA-256 JIT went **28.5 ms → 18.4 ms (~35% faster, ~9× native)**; correctness holds vs Unicorn (differential/fuzz/corpus).

## Real programs (SSE + string ops + a libc binary)

- **SSE (M8):** data movement (movdqu/movdqa/movaps/movups, movd/movq), logic (pxor/pand/por/pandn), packed integer arithmetic + shifts (paddb/w/d/q, psub, pcmpeq, psll/psrl, psrldq), and shuffles/pack (pshufd, punpckl*, packuswb, pinsrw) — plus memory-source forms. JIT uses Cranelift vector types; all interp==JIT==Unicorn. A **vectorized SHA-256** (-O3) runs three ways (native==interp==JIT); realistic SIMD benchmark ≈6× JIT-vs-interp.
- **String ops (M8-T5):** movs/stos/scas/cmps/lods with rep/repe/repne + the direction flag (std/cld). One shared restartable `string_run` routine used by the interpreter directly and the JIT via a registered helper.
- **First real libc binary:** a static **musl** `hello world` runs its full startup end-to-end (`_start`→`__libc_start_main`→`main`→`write`→`exit`), verified native==interp==JIT. Needed only `leave`, `endbr64`/`pause` no-ops, and shim syscalls `brk`/`arch_prctl`(FS/TLS)/`set_tid_address`.
- Scalar set beyond M1: shifts/rotates, mul/imul, div/idiv+`#DE`, high-byte regs, bswap, xchg, leave.
- **Float SSE/SSE2:** scalar+packed add/sub/mul/div/min/max (`ss/sd/ps/pd`, reg + mem source), `sqrt`, `movss/movsd`, int↔float and float↔float converts (`cvtsi2s*`, `cvt(t)s*2si` with truncate + round-to-even, `cvtss2sd`/`cvtsd2ss`), `ucomis*`/`comis*` compares, and the `andpd/orpd/xorpd/andnpd` bit aliases. JIT uses Cranelift float vector types; interp uses Rust `f32`/`f64`. x86 min/max (second operand on NaN/equal) lower to compare-and-select. A freestanding **Newton's-method sqrt(2)** runs three ways (native==interp==JIT). Out-of-range convert-to-int saturates in both backends (x86 integer-indefinite deferred).
- **Syscall passthrough (§12):** `open`/`read`/`close` forward to the host kernel through the shim (read-only, path-allowlist). A static musl **sha256sum** hashes a real on-disk file three ways (native==interp==JIT) — the engine drives a real libc program doing genuine host I/O.
- **Real production busybox.** An unmodified static-musl **busybox 1.37** runs `sha256sum` and `wc -c` on a real file, three ways (native==interp==JIT). The forcing function surfaced exactly: `bt/bts/btr/btc`, `cpuid` (reports plain SSE2 — no SSSE3/SSE4/AVX/SHA — so busybox uses its generic software hash), and a wider syscall shim (`mmap` bump arena, `munmap`, `writev`, `stat`/`fstat`, `rt_sigprocmask`, `ioctl`→ENOTTY, get/set uid/gid). `wc` then ran with **zero** new gaps — the engine generalizes across applets. `cpuid` is validated interp==JIT only (host features differ by design).
- **Real sqlite3 database engine.** An unmodified static-musl **sqlite3 3.51** runs an in-memory recursive query three ways (native==interp==JIT) — a full SQL engine as a free semantics fuzzer. Forcing function added: `cwd`/`cdq`, `bsf`/`bsr`, `pshuflw`/`pshufhw`, `pextrw`, `movhps`/`movlps`/`movlhps`/`movhlps`, and syscalls `clock_gettime`/`gettimeofday` (fixed epoch → deterministic), `access`, `fcntl`, `lseek`, `rt_sigaction`, `getpid`. sqlite's probes of `/dev/urandom`/`/etc/passwd`/`.sqliterc` fail gracefully; the pure query stays deterministic.
- **x87 FPU (true 80-bit) + real lua interpreter.** The x87 floating-point stack (fld/fild/fst/fstp/fistp incl. 80-bit fldt/fstpt, fadd/fsub/fmul/fdiv +p/r, fiadd/fimul/fisub/fisubr/fidiv/fidivr, fld1/fldz, fchs/fabs, fxch, fucomi/fcomi, fldcw/fnstcw/fnstsw/fnstenv/fldenv, fprem) is backed by a **software 80-bit extended float** (`f80::F80` — sign + 15-bit exponent + explicit-integer-bit 64-bit significand); each op rounds to a 64-bit significand round-to-nearest-even, matching hardware bit-for-bit (`CpuState.fpr` is `[F80; 8]`). Pure Rust, so identical on x86-64 and ARM64 (a double-double would keep ~106 bits and diverge from the hardware's 64-bit rounding). One shared `exec_x87` drives both backends. Forced by `busybox awk` `printf "%.6f", sqrt(2)` (musl formats via `long double`), which the old f64-backed register file rounded to `1.414213` vs native `1.414214`; now matches three ways. An unmodified **lua 5.2** runs a table/arithmetic/string script three ways (native==interp==JIT); the x87 differential vectors match interp==JIT==real 80-bit CPU, incl. subnormals and the fistp rounding-control modes. The pointer registers `FIP`/`FCS`, `FDP`/`FDS` and `FOP` are modelled: non-control instructions record them as SDM Vol 1 §§8.1.8–8.1.9 describe, and FXSAVE/FXRSTOR, XSAVE/XRSTOR, `fnstenv`/`fldenv` and the 16-bit `fnsave`/`frstor` carry them. FXRSTOR64 and XRSTOR64 load FIP canonical at the engine's 48-bit linear-address width and FDP whole (SDM Vol 3A §4.5.3 p. 4-6; xj-562.13).

## Completeness milestones

- **M6 — Self-modifying code (complete on both backends).** A store onto a page backing a translated block invalidates the overlapping cache entries; next execution re-lifts. `Memory` tags code pages (atomic bitmap) and records dirty code pages on write; the dispatcher drains them between blocks (`Vm::handle_smc`) and the cache range-invalidates by guest span. Ordinary vCPU and embedder write paths report: `Memory::write` (interp stores), `write_bytes` (loader/syscall), and — since task-329 — **compiled stores**, via an inline range test against a code watermark carried live in `MemCtx`, plus per-transfer reporting from masked/narrowing vector, string, x87 and `fxsave` helpers, which write through raw views of guest RAM. Child-view stores with a frozen tag snapshot remain outside this live-tag coverage (xj-aau.5). The compiled inner loop also leaves a chain when a code page goes dirty, so `handle_smc` gets its turn; without that the deferral lasted until the chain happened to end rather than one block. `tests/threads/smc.rs` runs every guest-self-patch case (plain store, `rep stos`, x87 store, and the low/high edges of the code range) on **both backends from one body** — a one-backend assertion is exactly how the JIT gap survived. **Cost, measured:** ~+9 hot instructions per compiled store (10.3 → 19.5 marginal) and ~10% on the store-heavy `memcpy` bench; every other workload inside its noise band. Code-page tracking spans the **whole** guest address space since task-323 — it was a bool per page capped at 4 GiB, so a guest whose `.text` sat high was not tracked at all; it is now a packed bitset with the same lazy-commit shape `WatchPages` uses. **Still deferred (§10):** the same-block case (a block writing its own page finishes on the old bytes) and a barrier that costs nothing in the steady state (`TASK-331`).
- **M7 — Multithreading (T1–T3 + atomics + a real threaded program).** Multiple `Vcpu`s run in parallel on host threads over one `Arc<Vm>`, sharing guest memory + the translation cache; `Vm`/`CachedBlock`/`CompiledPtr` are `Send + Sync`. **Locked ops are real atomics (T4b):** `lock add/…/inc/dec`, `xadd`, `xchg`(mem) → `AtomicRmw`; `cmpxchg`(mem) → `AtomicCas`; host `AtomicU*` (interp) / Cranelift `atomic_rmw`/`atomic_cas` (JIT). **A real multithreaded C program runs** (`tests/threads/mt.rs`): four pthreads increment a shared counter under a mutex → deterministic 400000 three ways, both backends. The harness services `clone` (fork the `CpuState`, spawn a host thread running the child vcpu over the same `Arc<Vm>`) and a real `futex` (per-address condvar WAIT/WAKE + the `CLONE_CHILD_CLEARTID` join protocol). **Ordering:** tiers cover JIT inline accesses, guest-memory helper calls and interpreter accesses on aarch64 (§8.2.3). `mfence`, CPUID and Real16 IRET carry full barriers on both backends in every tier. JIT `lfence`/`sfence` emit DMB ISH in every aarch64 tier; the interpreter uses Acquire/Release fences. Atomicity is implemented, but full x86 locked-op ordering is incomplete on aarch64 LL/SC paths, including `xchg` on LSE hosts.

- **Dynamic linking (musl).** A real `ET_DYN` PIE musl binary runs three ways (native==interp==JIT): `load_dynamic_elf` maps the exe + `ld-musl` at load biases with a full auxv, and the real ld.so relocates it in-guest. **The core was untouched** — the feature is entirely the ELF loader (`x86jit-elf`) + the mmap(`MAP_FIXED`)/`mprotect` shim, confirming the guest/OS boundary (§1).
- **Dynamic linking (glibc).** The harder rung: `ld-linux` opens and **file-backed-mmaps `libc.so.6` at run time**, resolves versioned symbols, and starts the program — three ways (native==interp==JIT). Root-cause chain fixed: fabricated `st_dev`/`st_ino` broke ld.so's object dedup (libc "was" the executable); `pslldq` was missing (ld.so's SSE2 strcmp); mmap read `fd=-1` as 64-bit and misclassified anonymous `MAP_FIXED` bss-zeroing as file-backed (stale `__exit_lock` → futex livelock). Debugged by an Opus subagent, verified independently.
- **CPython 3.13 — the interpreter summit.** An unmodified static-musl CPython runs `python3 -S -c` three ways (native==interp==JIT): a full bytecode VM, GC, arbitrary-precision ints, and the import machinery. Forcing function added SSE (`shufps/shufpd`, `cmp{ss,sd,ps,pd}` predicate masks, `psraw/psrad`, `punpckh*`, `pshufd`-mem, MXCSR ld/st + fences) and shim features (real `getdents64` streaming a snapshotted host directory, an `allow_dir` stdlib-tree passthrough with a `..` guard, `getcwd`/`readlink`/`gettid`, real `st_mode`). Stdlib served from a checked-in minimal `pyhome`.
- **JPEG decode — the SIMD-codec summit.** An unmodified, production **libjpeg-turbo `djpeg`** (static-musl) decodes a real `.jpg` to a PPM three ways (native==interp==JIT): the heaviest SIMD workload on the engine — inverse DCT, dequantization, upsampling, YCbCr→RGB, all through libjpeg-turbo's SSE2/SSSE3 kernels (its `cpuid` dispatch picks the SSE path from the advertised x86-64-v2 baseline). It needed **no new instruction lifting** — the SSE/SSE2/SSSE3/SSE4 surface built over the earlier rungs already covers a real codec's DSP. Only syscalls: `readv`, and `writev` skipping empty iovec segments. Integer IDCT is bit-exact → the pixels are a stable baked expectation.
- **gzip / gunzip — DEFLATE both ways.** busybox `gzip -c` and `gunzip -c` run three ways (native==interp==JIT): a checked-in `.gz` inflates to its text and that text deflates back to the exact 133-byte `.gz`. New instruction profile (bit-shifting, Huffman walks, LZ77) — needed **no** new lifting; the gap was purely syscalls: `dup`/`dup2` (aliasing a passthrough file) and making `read` consult the open-file table before the stdin buffer (busybox `dup2`s its input onto fd 0). Deterministic both ways (gzip's header MTIME is 0 for stdin input).
- **File-backed sqlite (INT-T10).** `sqlite3 <db> < ops.sql` runs three ways (native==interp==JIT) — a real on-disk database created and mutated through the engine, SQL piped on stdin. Added a bounded **writable-file passthrough** (`allow_write_dir`: `O_RDWR`/`O_CREAT`/`O_TRUNC` under a per-test temp dir only; `write`/`pwrite`/`ftruncate`/`fsync`/`unlink` on real host files) + a `stdin` buffer + `lstat` and no-op `chmod`/`chown`. Forcing function also filled `cbw`/`cwde`/`cdqe` (interp==JIT==Unicorn).
- **Jaguar-class ISA (x86-64-v2).** `cpuid` leaf 1 now advertises SSE3/SSSE3/SSE4.1/SSE4.2/POPCNT/CMPXCHG16B (the SSE4.2 feature baseline). A `-march=x86-64-v2` C program with intrinsics runs three ways (native==interp==JIT). Forcing function filled: `pshufb` (SSSE3 byte shuffle, reg + mem, via Cranelift `swizzle` with a 0x8F mask), `popcnt` (sets ZF, clears the rest), `crc32` (CRC-32C, shared bit-reflected routine — interp direct, JIT via a registered helper), `pextrb` (generic lane-extract, also backs `pextrd`/`pextrq`), and `pcmpgtq`/`pcmpeqq` (64-bit-lane compares). All validated interp==JIT==Unicorn. Advertising SSE4.2 didn't disturb glibc's ifunc dispatch — the existing glibc/CPython/lua/sqlite tests still pass.

## 2026-07 hardening pass (whole-codebase review → 19 fixes)

- A recall-biased multi-agent review of the whole codebase produced 19 issues, all fixed (labels `review-2026-07`, closed). Notable correctness/concurrency:
  - **SMC/cache under MT:** tier-up is now atomic vs invalidation (`upgrade` re-checks the epoch under the spans lock, rejecting a compile a concurrent SMC drop raced past — otherwise a spanless, permanently-uninvalidatable block); the SMC page-tag clear moved under the spans lock (closes the `clear_code_page` vs `mark_code` race); IBTC descriptor publish is `Release`; interpreter `rep`-string and x87 stores route through `Memory` (SMC `note_write` + region check) instead of a raw pointer; `Vm::unmap` invalidates the cache.
  - **x87 fidelity (pre-f80):** subnormal f64→f80 encoding + `fistp` rounding-control; **atomicity:** `lock neg`/`lock not` lower to atomic RMW (`RmwOp::Rsub` CAS loop for neg); **idiv** MIN/−1 raises `#DE` instead of panicking.
  - **Process model / runner:** real per-process pids; stdout flushed in syscall order (not completion order); a ticking virtual clock (`clock_gettime`/`nanosleep`) so deadline loops terminate; the guest heap placed above the image with an 8 MiB guarded stack matching the reported rlimit; `fcntl(F_DUPFD)`; rootfs path resolution contained (symlink/`..` escape).
  - **Cleanup:** dead code removed (`CachedBlock.guest_len`, `Exit::Breakpoint`/`Fault`), hot-path allocation/scan cuts (reused interp temps + syscall scratch, `region_at` last-hit cache, atomic hotness), a shared test guest-run harness (`x86jit_tests::guest::Guest`, −180 lines), conventions doc precision.

## Instructions & precision added post-review

- **`SHLD`/`SHRD` (double-precision shifts).** New `IrOp::DoubleShift`; interp + JIT (`emit_double_shift`, masked-count-0 no-op), CF/SF/ZF/PF, OF for count 1. Forced by `busybox sort -n`. Validated interp==JIT==Unicorn==native.
- **True 80-bit x87** (`f80::F80`) — see the x87 bullet above.
- **`vextract{f,i}128` memory destination + `fnstenv`** (tasks 208/230/231). A guest workload faulted on both instructions in the same run. `vextract{f,i}128 [mem], ymm, imm8` was a lift-side gap only — `IrOp::VExtractLaneWideM` and both backends already served the EVEX forms, so the `OpKind::Memory` case just routes to `lift_vextract_wide`; validated jit==interp **and** bit-exact against the real CPU. `fnstenv` stores the 28-byte environment through the normal guest-store path: control word exact, status-word TOP as `fnstsw` already reports, tag word **derived per the SDM** from the live `fpr[]` bytes rather than zeroed, and the SDM-mandated "mask all six FP exceptions after the store" side effect implemented. The 14-byte form (`66 D9 /6`) is refused outright. **`FIP`/`CS+FOP`/`FDP`/`FDS` are not modeled** — the image carries their post-`fninit` value. Validated against Unicorn with three measured, deliberate divergences: we write the reserved halves as `0xFFFF` and we mask the exceptions (both match silicon, QEMU does neither), and we skip `FIP`/`FDP` (Unicorn is right there — that's the named gap). *Superseded: the engine now models `FIP`/`FCS`, `FDP`/`FDS` and `FOP`; see the x87 bullet above.*
- **`fldenv`** (task-232) — the restore half of that pair, found at the guest's next fault: `d9 65 d8` in `powf` and `expf`, FreeBSD libm's `fenv` save/restore around transcendentals. Confirmed the `fenv_t` layout task-231 had inferred from shape alone (28-byte x87 env at `-0x28`, mxcsr at `-0xc`). The decision task-231 deferred, now made explicit on `x87::load_env28`: the **control word is honored in full** (it carries the rounding control `fist`/`fistp` read — dropping it would be wrong math with no trap), the status word contributes **TOP only**, and the tag word plus the whole `FIP`/`CS+FOP`/`FDP`/`FDS` block are **ignored** — symmetrically with `fnstenv` never having produced a real one, so the round trip loses nothing observable. A loaded control word that *unmasks* an exception raises nothing: this FPU models no FP exception and no exception flag, the same benign fiction the unmodeled MXCSR already is on the SSE half of the very `fenv_t` (`ldmxcsr` is a no-op, `stmxcsr` a constant `0x1F80`, task-82). 14-byte form refused, as with `fnstenv`. **`fnsave`/`frstor` stay refused**: they move the eight data registers, whose image is in *stack* order `ST(0)..ST(7)` while `fpr[]` is physical and `fxsave`/`fxrstor` here copy it physically — a register-file question with its own differential surface, not a consequence of the environment decision. Proven end to end rather than by parity alone (an unlifted opcode traps identically in both tiers): the tests assert `ExitKind::Hlt` and check `fistp` of `(0.75, -0.75)` under each restored rounding mode — `(1, -1)` nearest, `(0, -1)` down, `(1, 0)` up, `(0, 0)` truncate — with no `fldcw` anywhere in the body. Zero divergence from Unicorn; the fields the two engines disagree on in the image are exactly the ones `fldenv` discards. *Superseded: `fldenv` now loads the whole status word, the empty tags and the pointer block, and `fnsave`/`frstor` are lifted in 16-bit code; see the x87 bullet above.*
- **x87 integer-operand arithmetic** (task-233). `fiadd`/`fimul`/`fisub`/`fisubr`/`fidiv`/`fidivr`, both `m16int` (`DE /n`) and `m32int` (`DA /n`) — twelve encodings. The whole family was missing: `FpuKind` carried every *float*-memory form but no integer one, and of the x87 integer surface only load/store (`fild`/`fistp`/`fisttp`) existed. The lift composes two pieces that were already there — the int→F80 widening from the `Fild` arms and the arithmetic from the `F*MemF64` arms — so no new JIT plumbing. The reversed forms are proven not swapped by mutation testing (swapping `fisub`↔`fisubr` or `fidiv`↔`fidivr` fails the tests) on deliberately asymmetric values. `ficom`/`ficomp` stay unlifted: they report through the status-word condition codes C0/C2/C3, which the engine does not model (`fcomi`/`fucomi` work only because they write EFLAGS).
- **`F80::div`/`F80::sqrt` rounding — was a known gap (task-234), FIXED in `4acac26`.** The defect was real and went both directions (`-9/-3.5` → we said `…2493`, silicon `…2492`; `7/100.0` → we said `…5c28`, silicon `…5c29`): the sticky bit was folded in as `q | 1` on a quotient whose bit 0 is not always discarded, which corrupts the value at 64-bit significands and forces a tie at 65. Both now round from the true remainder, pinned by `div_and_sqrt_round_like_the_hardware` (29 sqrt + 100 div hardware witnesses). Measured 709 of 1799 cases wrong before, 0 after.
- **Legacy SSE `shufps`/`shufpd` with an m128 source** (task-235). `lift_shufps` took operand 1 with `reg_xmm(…).ok_or_else(unsupported_insn)`, so `shufps xmm, m128, imm8` (`0F C6 /r ib`) and `shufpd xmm, m128, imm8` (`66 0F C6 /r ib`) faulted while the register form worked. Lift-side only: `IrOp::VShufpsM` and both tiers already existed from task-191's VEX work, so the legacy path just needed the same `vec_src_dispatch!` shape with `a = d`. Critically it must **not** append `VZeroUpper` — legacy SSE preserves ymm 255:128 and only the VEX form zeroes it. Both facts are held by negative controls, not assumption: injecting a stray `VZeroUpper` fails the test, and reverting the lift fails it too.
- **Method note: `jit_eq_interp` alone cannot prove a lift exists.** An unlifted opcode traps *identically* in both tiers, so a pure parity test passes against a completely missing lift — observed directly while writing task-235's test. A lift test has to assert the run actually reached `Hlt` and check the result against an independently derived expectation (or the native oracle), not merely that the two backends agree.

## Coverage caveats — read `isa-coverage.md` as a floor, not a ledger

The generated map ([`compat/isa-coverage.md`](compat/isa-coverage.md)) mis-stated coverage in two structurally different ways, both found while landing the lifts above. The first is **fixed**; the second stands:

- **Memory forms were invisible — FIXED (`b9a9543`, task-325).** `x86jit-tests/src/compat.rs` synthesized `*_or_mem` operand kinds as **the register alternative** only. So `Shufps_xmm_xmmm128_imm8` was probed as `shufps xmm, xmm, imm8`, scored *lifted*, and stayed that way while the m128 form faulted; `vextract*` was over-reported the same way. The probe now builds **both** forms and reports a Code that lifts only one of them in a separate `reg_only` column — **194 long-mode codes** turned out to be in that state. The same blind spot existed in the fuzzer and is now closed too: `cargo xfuzz --mem` re-runs the AVX campaign with every memory-capable VEX op taking its last source from memory. Its first 90-second run found one wrong-result defect (`vpblendw ymm, ymm, m256` read a fixed 16 bytes) plus eight unlifted memory forms.
- **Single-memory-operand shapes are excluded outright.** Instructions whose only operand is memory — `Fnstenv_m28byte`, `Fimul_m32int` — land in the **`unencodable`** bucket, which the percentages drop. That is why lifting the whole x87 integer-arithmetic family and `fnstenv` moved no counter at all, and why the x87 memory-operand surface is under-reported.

## Performance snapshot (`bench/history/<sha>.json`)

- `cargo run -p x86jit-bench --release -- record` on one host. JIT wins hot loops (fib32 ~9×, SHA-256 ~11× over interp, ~11× native) but eager-JIT one-shots (sqlite/lua) are compile-bound (~50× slower than interp); `Vm::set_tier_up_after` (opt-in FD tiering) is the answer for one-shot workloads (sqlite 25×, lua 10× faster with tier-up). Numbers are host-specific; compare only same-host records via `-- compare <refA> <refB>`.
- **Background tier-up (bg-tier, doc-22) — delivered, opt-in.** `Vm::set_tier_up_background(true)` compiles hot blocks on a backend worker thread and swaps them in when ready (via the epoch-guarded `cache.upgrade`, decision-4), so the vcpu never stalls for a compile. `-- experiment` (one host, min of 3, eager vs inline tier=50 vs background tier=50): **sqlite 1209 ms → 100 ms (12×) → 32 ms (37.9×)**, **lua 510 → 98 (5.2×) → 29 (17.4×)**, **go-startup 771 → 64 (12×) → 24 ms (31.7×)**, sha256 19 → 14 → 12 ms, fib32 unchanged (blocks too small to tier). Background is 2.6–3.8× faster than inline tier-up on startup-heavy images (the compile overlaps continued interpretation). Kept opt-in (the differential/fuzz corpus must not depend on *when* the interp→compiled switch lands); the `x86jit-run` flip from inline→background is gated on this data (doc-22 #4).
- **Threaded virtual clock (VCLK, doc-6 (unemulinux) / decision-2 (unemulinux)) — delivered.** In mt mode (after the first `clone`) the guest reads a rate-controlled **virtual** monotonic value (a shared `AtomicU64`, per-read quantum + idle-only wait credits) instead of host wall-time, while `nanosleep`/`futex`/`epoll_pwait` keep really blocking. This makes perceived time backend- and load-invariant, so **eager-JIT `go_http` now serves** (was 100% empty: Go's runtime saw ~19 ms of wall-time between adjacent `time.Now()` reads under per-block compilation and its machinery blew). Wait credits use an idle-only CAS gate (`try_advance_from`), not `fetch_max` — the latter re-couples virtual time to real for free-running periodic timers (sysmon, `time.Tick`), which an architect review + the eager-JIT gate caught before it shipped. Single-threaded execution is untouched (deterministic tick clock; the differential corpus is bit-identical). Supersedes decision-1 (unemulinux)'s clock-value domain. Separately, the `go_http` interp *load-flake* was a non-clock fixture bug (exit-before-response-flush), fixed in `httpserve.go`.

## In flight

- **The live board is beads** (`bd status`, `bd ready --exclude-type epic`); the counts that
  stood here were stale and were dropped on 2026-11-04. This section is a summary, not a
  roadmap, and the threads below predate that date — check each against `bd` before relying
  on it. Open threads worth naming then: two perf investigations
  (per-guest-instruction cost, and inlining the watch-bit test into generated stores), an
  AVX/VEX fuzz campaign with three open correctness bugs it surfaced (`vcvtps2ph`
  directed-rounding at underflow, legacy `packsswb`/`packssdw` clearing the ymm upper, `SAR`
  CF for counts at or above the operand width), and a standing audit of legacy-SSE ops that
  clear the ymm upper where hardware preserves it.
- **What still holds.** Two backends agree on the corpus, the fuzzers, a vectorized SHA-256,
  self-modifying code, 8-way threading, a contended atomic counter, the **x86-64-v2 (Jaguar)
  ISA**, and the **M7 TSO barrier tiers on ARM** — all on both the x86-64 and the AArch64
  runner.
- **What moved, and what that costs.** The ladder of real production programs — busybox,
  sqlite3, lua, CPython, the Go servers — is in
  `unemulinux` with the Linux userland that makes
  running them possible. The coverage is unchanged; a lifter change is still validated
  against that ladder. What changed is where the job runs: it now spans two repositories,
  so wiring unemulinux's CI to x86jit changes is the piece of plumbing this split buys
  itself. Nothing is dropped — it is just more work to trigger.
- **`F80::div`/`sqrt` rounding is fixed** (`4acac26`) and pinned by value against
  hardware. The control word, the environment round trip and the special encodings landed
  in TASK-324; the exception flags, `#MF` delivery, the stack-fault flag with C1, the condition codes
  and `ficom`/`ficomp` in TASK-328 — which is now closed.

## TSO litmus qualification — aarch64 macOS (2026-12-06)

Measurement for xj-0w3.2 at base `ae201e55`. Each shape used 20,000 independent
cells. Values below are **relaxed outcomes @ elapsed seconds**, including VM
setup, compilation, warm-up, execution and readback. All 72 cells ran; IRIW uses
four workers, the other shapes two. Nextest was limited to eight slots and
serialized the litmus tests. No x86-64 result or runtime is claimed here; those
measurements remain for CI. No CI scheduling changes are part of this work.

| backend | tier | SB | SB+mfence | SB+xchg | SB+lock add | MP | LB | 2+2W | IRIW |
|---|---|---|---|---|---|---|---|---|---|
| interp | Fast | 0@0.064 | 0@0.061 | 0@0.070 | 0@0.066 | 0@0.064 | 0@0.064 | 0@0.063 | 0@0.145 |
| interp | AcqRel | 0@0.080 | 0@0.080 | 0@0.085 | 0@0.097 | 0@0.065 | 0@0.066 | 0@0.085 | 0@0.397 |
| interp | FullTso | 0@0.086 | 0@0.064 | 0@0.096 | 0@0.091 | 0@0.083 | 0@0.077 | 0@0.078 | 0@0.120 |
| block | Fast | 0@0.025 | 0@0.031 | 0@0.023 | 0@0.039 | 0@0.021 | 0@0.032 | 0@0.025 | 19@0.036 |
| block | AcqRel | 0@0.018 | 0@0.018 | 0@0.019 | 0@0.019 | 0@0.018 | 0@0.018 | 0@0.018 | 0@0.024 |
| block | FullTso | 0@0.017 | 0@0.016 | 0@0.017 | 0@0.017 | 0@0.016 | 0@0.017 | 0@0.017 | 0@0.024 |
| region | Fast | 0@0.024 | 0@0.027 | 0@0.030 | 0@0.031 | 0@0.045 | 0@0.025 | 0@0.044 | 0@0.069 |
| region | AcqRel | 0@0.034 | 0@0.033 | 0@0.047 | 0@0.064 | 0@0.027 | 0@0.042 | 0@0.037 | 0@0.097 |
| region | FullTso | 0@0.047 | 0@0.035 | 0@0.042 | 0@0.038 | 0@0.042 | 0@0.033 | 0@0.041 | 0@0.095 |

The production source-publication mode was `Degraded` in every cell: macOS has
no public process-wide memory-ordering primitive in this engine's source
publication protocol, so every guest store receives a full writer fence
(`process_barrier.rs`, `Memory::code_range_ptr`). That suppresses plain SB and
narrows the MP observation window. **MP under Fast was absent**, consistent with
these additional store fences and finite sampling; reader-load reordering is
still possible. Block/Fast IRIW exposed it 19 times. These results qualify this
engine configuration, not the underlying host hardware without those fences.

The architectural checks follow SDM Vol 3A §11.2.3.4 (plain SB allowed),
§11.2.5 (MFENCE), §11.2.3.9 (locked operations), §11.2.3.2 (MP and 2+2W),
§11.2.3.3 (LB), and §11.2.3.7 (IRIW). Explicit fences and locked operations
are checked in every tier; MP/LB/2+2W/IRIW are strict under AcqRel and FullTso.
Fast observations and every plain-SB count are reported.

Eight cells retain narrowly scoped anticipated failures owned by **xj-0w3.4**:
block/region × Fast/AcqRel × SB+XCHG/SB+LOCK ADD. They cover the documented
compiled aarch64 LL/SC ordering limitation; all eight were XPASS (no forbidden
outcome observed), with the production writer fences masking that gap here.
FullTso and every interpreter cell remain strict. The interpreter tier barriers
and the explicit-fence fix (xj-0w3.1) are already present at the measured base;
no historical before-fix x86 measurement is fabricated.

**Sensitivity controls.** The immutable-code, precompiled region/Fast control
uses the existing test-only `with_barrier_success` hook to remove unrelated
source-publication fences. There were zero uncached executions. The deliberately
fence-less SB guest produced **3,984 / 100,000** relaxed outcomes in **0.083 s**;
the corresponding guest with MFENCE produced **0 / 100,000** in **0.049 s**.
The forbidden-outcome checker rejects the fence-less observation as an MFENCE
failure. The same separately retried sensitivity assertion runs on x86-64.
This control is not a production host-TSO qualification result.

The plain-load spin terminated with `budget=None` in every backend/tier.
Region runs use `with_superblocks`, a tier-up policy selecting `OptLevel::Speed`,
and a forced compiled loop region; the loop itself has no stores. Positive
subprocess runtimes were:

| Backend | Fast | AcqRel | FullTso |
|---|---:|---:|---:|
| Interpreter | 0.059 s | 0.040 s | 0.043 s |
| Single block | 0.060 s | 0.059 s | 0.056 s |
| Speed region | 0.057 s | 0.054 s | 0.043 s |

Deliberately hoisting the load before the loop caused all three region-tier
controls to time out after flag release (2.011 / 2.005 / 2.006 s). The parent
requires the release marker before accepting a negative-control timeout and
kills/reaps the child. Positive hangs fail. Load re-execution participates in
coherent memory (SDM Vol 3A §11.2.2); a cached loop value cannot observe release.

**Budget and entry point.** The full matrix took **3.865 s**, the spin test
**6.506 s**, smoke **0.154 s**, and the fence control **0.143 s**. The whole
nextest run took **10.669 s**; individual matrix cells were **0.016–0.397 s**.
The full matrix and spin controls are in `.config/slow-tests.txt`, synchronized
with `scripts/test-tiers.py sync`; smoke and the short fence control stay fast.
The x86-64 runner must still establish its timings. No timeout budget was raised.

`x86jit_tests::tso::run_suite(factory, trials)` returns per-tier/per-shape counts,
timings, source-publication mode and compiled-cache witnesses. The factory takes
a `VmConfig` and returns a fresh VM with the backend/policy to qualify.
`run_shape` runs one cell. `Counts::violates()` checks tier promises;
`Counts::violates_tso()` also rejects Fast's architecturally forbidden outcomes
when qualifying a host-TSO declaration. The library has no expected-failure
exemptions. See spec.md §8.2.3 and the module rustdoc.

**Validation.** `cargo fmt --check`; clippy with all targets/features and
`-D warnings`; all four litmus tests; 1,090 codegen/memory tests; 752 core-library
tests; 192 Python script tests; and both generated-unit digest tests passed.
Digests were not blessed or edited. Cargo used four build jobs and the PATH
Rust 1.98.1 toolchain with LLVM's linker to avoid the inherited SDK/linker
mismatch. The direct-rustc core fixture used the same linker through a temporary
compiler wrapper, with the already built binaries reused by nextest. No engine
code changed. Beads was not run; this report preserves the measurements in the
repository instead of writing task notes through the database.

## CI — the AArch64 JIT is exercised on real hardware

- **Current CI:** GitHub Actions in `.github/workflows/ci.yml` triggers on every
  push (including `ci/*`), pull request and manual dispatch. Code changes run the
  full tier on `ubuntu-24.04` and `ubuntu-24.04-arm`: three Unicorn-enabled shards
  include codegen `jit`/`superblock`, threads (`mt`, `tso`, fences and atomic-store
  coherence), ISA x87/FP and differential tests. Dispatch always runs the full
  gate. Docs-only diffs run formatting and the guest-agnostic guard; a main push
  whose identical commit already passed all test parts can reuse that run.
  The ARM lane executes generated AArch64 code on hardware; it has no native x86
  oracle, so interpreter/JIT, Unicorn and independent witness values carry it.
  macOS is checked locally ([decision-26](../decisions/decision-26%20-%20GitHub-as-the-primary-forge.md)).
  See [`commands.md`](commands.md) § Git remote and CI. The paragraphs below are
  the history of the first GitHub ARM lane.
- **First ARM lane (historical).** [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) initially built, clippy-linted, and tested on `ubuntu-latest` (x86-64) and `ubuntu-24.04-arm` (aarch64) via the Nix devShell (Unicorn oracle included). At its introduction it was manual (`workflow_dispatch`) only; current triggers and coverage are described above. The Nix store and the cargo build (deps like unicorn-engine/cranelift) are cached in the GitHub Actions cache, so re-runs don't re-download the toolchain or recompile dependencies. Two ARM-only latents it caught the first time it actually ran the suite (both fixed): a `barrier_tests` `Helpers { .. }` literal missing the `fxstate` field (compiles only on ARM), and the OCI three-way tests exec'ing the x86 ELF natively on ARM (now `cfg`-skipped like `reference`). On x86 the whole-program tests run the guest ELF natively (native==interp==JIT); on ARM the native leg is skipped (a host can't exec an x86-64 ELF — see `x86jit-tests::reference`) and interp==JIT + interp==Unicorn carry the validation. **Every real program — busybox, sqlite, lua, glibc/musl dynamic hellos, pthreads, the Jaguar SSE4.2 fixture, and CPython 3.13 — passes interp==JIT on the AArch64 backend.** This is the first time the Cranelift ARM64 codegen runs against the full corpus on real ARM hardware.
- **First ARM-only bug it caught:** the `cmp{ss,sd,ps,pd}` predicate mask fed Cranelift a vector `fcmp` with the `UnorderedOrGreaterThan{,OrEqual}` float condition codes (NLT/NLE), which its AArch64 backend can't lower (panicked in `lower_fp_condcode`). Fixed by building the mask from only `Equal`/`LessThan`/`LessThanOrEqual` + bit-negation/self-compares — byte-identical on x86, now lowerable on ARM. Surfaced only by CPython (the one program using those predicates), only on the ARM runner.
- **M7 memory tiers and explicit fences.** On aarch64, `Fast` uses LDR/STR; `AcqRel` emits DMB ISH before stores and after loads; `FullTso` emits DMB ISH after each load and store, with no leading store fence. x86 inline code is tier-independent. Interpreter ordinary accesses use matching fences on aarch64, including cold blocks, fallback execution and MMIO replay. JIT guest-memory helpers use `call_memory_helper`: `AcqRel` fences before writes and after reads; `FullTso` fences before reads and after all memory calls; `Fast` adds none. Interpreter helpers match this policy, and post-call barriers cover partial progress before faults/exits (§8.2.3). MFENCE, CPUID and Real16 IRET carry full barriers in every tier on both backends. JIT LFENCE/SFENCE emit DMB ISH in every aarch64 tier as conservative full fences for explicit ordering, and no extra barrier on x86 while non-temporal guest stores use ordinary host stores. Locked operations remain atomic, but aarch64 LL/SC sequences lack the full x86 ordering guarantee: non-LSE RMW/CAS and XCHG even with LSE have no trailing DMB. Deterministic byte tests cover both ISAs, and bounded litmus tests exercise explicit fences. Leaner STLR/LDAPR lowering remains a future optimization.

## Broken / regressions

- None. Remaining `todo!()`s are milestone markers: the Cranelift/JIT backend (M4, `execute`'s `Compiled` arm; `run_compiled`), `complete_mmio_read` (M2), and `SoftMmu` mapping. They panic if reached, marking the milestone that fills them.

## Task status

Regions, SMC invalidation, multithreading, memory tiers on both backends and SIMD have landed as described above. These milestone labels do not imply complete semantics; current work is tracked in beads (`bd ready --exclude-type epic`). In particular, aarch64 LL/SC locked-op ordering remains incomplete (§8.2.3).

See [`deferred.md`](deferred.md) for deliberate deferrals.
