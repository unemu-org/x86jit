---
id: doc-3
title: 'Coding conventions'
type: guide
created_date: '2026-07-06 11:25'
---

# Coding conventions

Generic conventions that apply regardless of stack. Stack-specific rules live in the **Stack-specific** section at the bottom.

## File naming

- Rust: `snake_case` modules, one primary concept per file. Co-locate tightly related items.
- Keep the module map in [`architecture.md`](architecture.md) in sync when you add a module.

## Imports

- Cross-crate imports use a crate's **public API**, never a `pub(crate)`/private item. That public API has two tiers, both part of the contract:
  - the flattened `lib.rs` re-exports — the embedder-facing surface (`Vm`, `Exit`, `Reg`, …); prefer these;
  - deliberately `pub` modules for tightly-coupled consumers — e.g. `x86jit-core`'s `jit_abi`, `lift`, `interp`, `x87`, `state`, which the `x86jit-cranelift` backend and the test crates import directly (the backend needs the shared `divide`/`string_run`/`exec_x87` helpers and the ABI constants; tests need `lift_block`). These paths are stable API, not internals.

  So: reshuffling *within* a module is safe; moving a `pub` item *between* modules (or narrowing its visibility) is a breaking change.
- Inside a crate, prefer `crate::module::Item` over long relative chains.

## Comments

- **Default: no comment.** Names do the work.
- Add only when the *why* is non-obvious: hidden constraint, subtle invariant, workaround for a specific bug, surprising x86 semantics.
- Never explain *what* the code does — well-named identifiers already do that.
- Don't reference the current task / fix / PR ("added for X", "handles case from #123") — that belongs in the commit message, not the source file.
- **Do** cite the spec.md section that a piece of code implements (e.g. `// §7.1 effective address`) — the spec is the shared map.

### Citing an external authority

The spec is the map of *our* design. When a piece of code encodes a fact about **somebody
else's** hardware or ABI, cite the source of that fact too, and cite it precisely enough
that a reader who was not there can check it:

```rust
// SDM Vol 1 §8.1.7: two tag bits per PHYSICAL register R(i), not per stack slot.
// SDM Vol 2, FIDIV: ST(0) = ST(0) / m32int; FIDIVR reverses the operands.
// psABI A.2.1: syscall args are RDI, RSI, RDX, R10, R8, R9 — R10, not RCX.
```

- **Name the volume and the section.** `// per the SDM` is not a citation: it cannot be
  checked, and it looks like one, which is worse than saying nothing.
- The sources live in [`oracles/`](https://github.com/unemu-org/oracles), pinned by
  version and sha256 — the Intel SDM, the AMD64 APM, the psABI, the Linux syscall tables.
  See [`PROVENANCE.md`](../../PROVENANCE.md) for what each one is authoritative *for*.
- **Cite the AMD APM when it disambiguates something the SDM leaves undefined** — and say
  which manual you are citing, because "undefined" in one is not "undefined" in the other.
- An **oracle is not an authority.** Unicorn and the host CPU are things we compare
  against; when one disagrees with us, the manual settles it. Where we deliberately
  diverge from an oracle, record the measured values and the reason next to the test that
  excludes the case — never exclude it silently.

## Commits

- Conventional Commits by default (`feat:`, `fix:`, `chore:`, `docs:`, `refactor:`, `test:`, `release:`).
- GPG-signed. The `gpg-uid-guard` pre-commit hook refuses to sign if `user.email` has no matching UID on `user.signingkey`.
- **Never commit without explicit user request.** This rule supersedes any plan acceptance.

## Fault atomicity — commit last

**An instruction may not commit any guest-visible state until every read that can fault
has succeeded.** Compute into temporaries; write registers and memory at the end. A
precise fault leaves the destination unchanged and names the address that actually
faulted (spec.md §16, `TASK-305`).

Where this actually bites:

- **A wide operand is several accesses.** A 256-bit memory source is two 16-byte loads,
  a 16-byte load is two 8-byte reads. Writing the low half and then faulting on the high
  one leaves a partial destination — and `dst == src1` is legal, so on retry
  `vaddps ymm0, ymm0, [mem]` reads its own output and adds the low lanes twice.
- **A pre-copy is a commit.** An IR op declared in-place (`dst = op(dst, [addr])`) makes
  the lifter emit `VMov dst, a` first, which lands before the faulting load. Carry the
  first source in the op instead — `IrOp::VHFloatM` is the shape that does this right.
  Fixing only the backend leaves the IR inviting the next one to repeat it.
- **Report the sub-access, not the operand base.** The base is an address the embedder
  has already mapped; it maps it again, retries, faults identically, and loops. It cannot
  work around this, because by then the information is gone. `vload`/`vstore` return the
  faulting transfer — address, width *and*, for a write, its own bytes — in `VecFault`
  for exactly this reason. Announcing the operand's 16 bytes beside one transfer's
  address is the same defect wearing a different hat.
- **A resumable instruction must remember what it already got.** The retry re-executes
  the *whole* instruction, so one answer per attempt cannot finish a multi-transfer
  access: the first transfer consumes it, the second traps, and the next attempt starts
  over with the first trapping again. `CpuState::mmio_parts` records answered transfer identities
  (addresses, Machine read visits, or string operand slots), and they are dropped when the instruction completes — otherwise a loop
  re-reading one MMIO register gets the first iteration's value forever.

**A differential test cannot check any of this, and that is the point of writing it
down.** `jit_eq_interp` compares two tiers that share the IR — and, for the wide
handlers, shared the bug. It also compares state after a *completed* run, so a trapped
instruction's partial state is precisely what it never looks at. These properties need
tests that assert against the architecture directly; `x86jit-tests/tests/memory/fault_atomicity.rs`
is where they live.

## Phase / milestone discipline

- Don't pre-empt later milestones (spec.md §12). If something belongs to M4 (JIT) or M7 (multithreading), don't half-implement it during M1 work.
- The `todo!()` stubs are milestone markers — fill them in milestone order, not opportunistically.
- Don't add error handling, fallbacks, or validation for scenarios that can't happen at the call site. Trust internal code; validate only at system boundaries (the public `map`/`write_bytes`/`run` surface).
- If a refactor would be cleaner alongside a fix but isn't required, defer it — open an issue instead.

## Optimization rows

### Accepted by the maintainer 2026-12-03 (xj-zw2.10)

Every cache or optimization of the Machine and legacy dispatch is a row of
[`optimizations.md`](optimizations.md), marked beside its type with
`// Optimization row: <name>.`; `scripts/tests/test_optimizations.py` checks
the rows against the code. For a new one:

- **The landing adds its row.** Every column filled from the code, `UNKNOWN`
  where nobody has established it, never a guess. Its clocks are
  `vm::invalidation::Clock` variants; a clock it needs that does not exist is
  added there first, with the events that advance it.
- **Budgets per landing: at most 400 product lines, and at most one new cache
  or one new piece of state.** Tests and docs do not count.
- **A new field in `Execution`, a `State` or `Compiling` names its clock** in
  its comment: the `Clock` that refuses what it holds, or `none` and why.
- **No new map keyed by `MachineBlockKey`.** A unit's state belongs in its
  record (`cache::MachineUnit`), not in another map parallel to it.
- **One mechanism per landing.** Two optimizations that each need the other
  land in sequence, each with its row and its measurement.
- **Above 400 product lines, the maintainer agrees first** on a return
  threshold: the measured benefit below which the change goes back out.

## When in doubt

- Read the relevant spec.md section (every module cites one) and the matching ADR in [`../decisions/`](../decisions/).
- Check `bd ready --exclude-type epic` / `bd show <id>` for active work.
- Ask the user. Solo project — they're the only deciding authority.

---

## Stack-specific (Rust)

- **Edition:** 2021. **MSRV:** 1.95 (workspace `rust-version`).
- **Lints:** `cargo clippy --all-targets --all-features -- -D warnings` must pass. No warnings in committed code.
- **Error handling:** typed enums per layer (`LiftError`, `MapError`, `MemError`, `MemTrap`, `FaultKind`) — **no `anyhow`/`thiserror` in the core**. The public failure surface is `Exit` (§5.2); lift errors map to `Exit`, they never panic (§7.3).
- **`unsafe`:** confined to the JIT boundary — the compiled-block ABI (§8.2.1) and `CompiledPtr`'s manual `Send + Sync` (§9.1). Every `unsafe` block carries a `// SAFETY:` note. No `unsafe` in the interpreter path.
- **`#[repr(C)]` on `CpuState`** is load-bearing: field offsets are a contract with codegen (§8.2.1). Don't reorder fields without updating the offset logic.
- **x86 semantics traps** (the silent-bug sources, spec.md §16) — encode each once, centrally:
  - 32-bit register writes **zero** the upper 32 bits; 16/8-bit writes preserve them. Encode in the GPR write path, not per-lift (§7.1, §8.2.1).
  - **Legacy (non-VEX) SSE vector ops write only bits 127:0 and PRESERVE bits 255:128 (and above).** Only the VEX/EVEX encodings zero the upper: VEX.128 clears 255:128, VEX.256 clears 511:256. Since the interp/JIT share one IR op across the legacy/VEX.128/VEX.256 forms, this upper-half decision belongs in the **lift**, not the compute arm — emit `set_vec_low` (writes the low 128, leaves the rest) for the legacy form, and add a trailing `VZeroUpper` on the shared op for the VEX forms; never blanket-`set_vec` (zero-extend) a legacy op. Audited empirically for all 62 legacy-SSE vector ops (interp matches the real host CPU with a pre-dirtied ymm upper); the only two that wrongly zeroed — `packsswb`/`packssdw` — were fixed by moving the decision to the lift (tasks 196/200/203). This replaces the earlier unverified "x86jit models legacy SSE as clearing the upper" claim, which lived only in a fuzz comment and was false.
  - Memory operand ≠ `Val`: it needs effective-address computation + `Load`. Use the operand-lowering helpers (§7.1).
  - Read-modify-write (`add [mem], rax`): compute the effective address **once**, reuse for `Load` and `Store`.
  - RIP-relative is computed against the *next* instruction — use iced's value, don't recompute.
  - FS/GS segment base adds to the address for TLS accesses.
  - Flags use a **`FlagMask`, never a `bool`**: `inc`/`dec` keep CF, logic ops force CF=OF=0, shifts update flags only when count ≠ 0 (runtime-conditional). iced says *which*; you encode *how*.
  - Flags are also **input**: `adc`/`sbb` consume CF; `setcc`/`cmovcc`/`rcl`/`rcr` read flags as data (`GetCond`). Lift can't skip these — 128-bit add chains need `adc`.
  - **Instruction atomicity (pitfall #0):** within one guest instruction emit all trapping ops (load/store) *before* any state commit (WriteReg, flags), or a fault-retry corrupts state. Bake into the lowering helpers (§7 pitfall 3).
  - **Width is a field, a family is an enum — never a name.** An op that comes in 32/64-bit (GPR) or 128/256/512-bit (vector) forms is **one** `IrOp` carrying `size: u8` / `bytes: u16`, lifted from every width by passing the field — never `FooOp32`/`FooOp64` or `VLoad256`/`VLoad512` variants (each of which would triple the interp+cranelift arms). A set of related ops sharing a shape (packed arithmetic, BMI bit-ops, bitwise logic) is **one** op + an operation enum (`PackedBinOp`, `VLogicOp`, `BmiOp`): adding an instruction is a new enum variant + a compute arm, not a new op × N backends. Reuse before adding: a flagless shift (`sarx`/`shlx`/`shrx`) is an existing shift op with `FlagMask::NONE`; `movbe` is load/store + `bswap`. When an opcode is obviously extensible later (more widths, sibling ops), design the seam now — the field/enum — rather than a one-off that a second variant forces you to rewrite. Precedents: `VPackedBin{op,lane}`, `VLoadWide{bytes}` (task-118.2), `lift_unary_op0` (task-120).
- **Aliasing / ownership (the two structural rules that hit early):**
  - Guest RAM is `&Memory` with interior mutability (`UnsafeCell` + manual `Sync`), `write(&self)` — **never `&mut Memory`**. It's shared across vcpus; `&mut` can't model M7 (§8 pitfall). `CpuState` stays `&mut`, per-vcpu.
  - The backend is an **injected `Box<dyn Backend>`** (`Vm::with_backend`), not a config enum — the core can't name the downstream JIT crate (§4.1).
  - JIT inlined memory access needs a bounds+permission check or guard pages — raw `host_base+addr` is host UB (§8.2.3).
- **Extensibility seams (spec.md §17) — keep the discipline, don't build machinery:**
  - Pass the guest mode as a value (`CpuMode`: `Long64`, `Compat32`, or interpreter-only `Real16`); never hardcode the literal `64` at `Decoder::new` or assume "segments are always 0" ad hoc (§17.3).
  - Address computation goes through the single `effective_address` helper — no lift computes an address itself. This is seam 3; it's also just correct for RMW/FS-GS (§17.5).
  - **Do NOT** add speculative `trait ExecutionMode`/`AddressingMode` abstractions. Keep mode handling grounded in the implemented modes; full protected-mode segmentation and a Real16 JIT tier remain deferred. Loaders must select a supported decode mode explicitly.
- **Test strategy:** differential testing is the primary oracle — run a block natively on an x86 host and compare state; interpreter is the oracle for the JIT (§13). Per-instruction unit tests cover edge cases (overflow, zero, sign). Decoder fuzzing must never panic. Whole-program native-vs-JIT differential is the macro integration oracle (testing.md §12).
