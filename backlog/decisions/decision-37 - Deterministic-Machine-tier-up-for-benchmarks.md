---
id: decision-37
title: 'Deterministic Machine tier-up for benchmarks'
date: '2026-12-03'
status: accepted
---

Proposed 2026-12-03 for bead xj-to9.155, at 78d381f7. Accepted by the maintainer 2026-12-03: option A1 (synchronous Machine compile at the threshold when set_tier_up_background(false); amends decision-30 §2 item 1); Q3 yes (benchmark JIT cells switch to it, one background cell per workload stays as the production reference).
Options A and C change one accepted text, decision-30 §2 item 1 ("With background off,
Machine code stays interpreted ... The synchronous switch point witnesses need stays
`MachineJitMode::Forced`, test-hooks only"), which itself narrowed decision-27 §2.2. Option
B changes no accepted text. No code changes with this record. Every cost is ASSUMED unless
it says MEASURED.

# Deterministic Machine tier-up for benchmarks

## Context

### What compiles Machine code today

| Piece | Where | Behaviour |
|---|---|---|
| Admission | `compiled/admit.rs` `production` / `compiles` | Production compiles only with `set_tier_up_after(Some(T1))` **and** `set_tier_up_background(true)` and a backend with `compiles_machine()`; test modes compile under `MachineJitMode` |
| Hotness | `compiled/enter.rs` (`slot.hot >= tier_up_after`) | A memo slot counts its block's eligible turns; at T1 it calls `tier_up` |
| Request | `compiled/enter.rs` `tier_up` | Claims the key (`begin_machine_tier_up`), then: production → `Backend::tier_up_async` (Queued / Busy / Unsupported); `Forced` and `Delayed` → `materialize_machine` on the vCPU and `publish_machine` at once |
| Publication | `compiled/publish.rs` `drain`, called at the top of a turn when `vm.cache.machine_inflight()` (`vm/legacy.rs`) | Publishes whatever the worker has finished (`tier_up_finished`), under `EngineSection` `TierUpWait` and `Publish` |
| Worker | `x86jit-cranelift/src/lib.rs` `submit_tier_up` | Queue of `TIER_QUEUE_CAP` = 64, Machine requests newest first; a full queue or code-space pressure returns `Busy` |
| Test modes | `compiled.rs` `MachineJitMode` | `Forced`: every eligible block compiles synchronously at its first execution (T1 ignored). `Delayed(k)`: as Forced, entered only after k more eligible turns of its memo slot. `Scripted(seed)`: no generated code. All behind `test-hooks` (`set_machine_jit_for_test`, `X86JIT_TEST_MACHINE_JIT`) |

So a production Machine unit is entered from the first turn after the worker finished it,
and that turn depends on host compile latency, the worker's queue order and whether a
submission met a full queue (`Busy` retries at the next threshold). Guest results do not
depend on it (decision-23 §8, decision-27 §2.2: interpreter and compiled code run the same
IR and switch only at block boundaries). Performance does: MEASURED by the maintainer,
**±1-2 %** on one game cell between runs of identical code. That noise is the same size as
the gains the optimization beads are trying to show.

### What a fix must give

- **Determinism.** For one vCPU and a guest whose inputs depend only on its own position
  (not host time), the set of (unit, first step it is entered at) pairs is a function of the
  guest execution alone.
- **Zero cost when off.** No new load or branch on the per-turn or per-block hot path.
- **Fidelity.** Benchmarks should measure code that production would run.
- **Safety.** The code lifetime (epochs, reclamation threads) and host interruption keep
  working.

## Decision

Pick one of three options.

### Option A: synchronous Machine compile at the threshold (recommended)

At T1 the vCPU compiles the block itself through `materialize_machine` and publishes it at
once, as `Forced` does today, but gated by the production threshold instead of T1 = 1.

- **Determinism.** Publication happens on the exact turn whose `slot.hot` reaches T1. There
  is no queue, so no `Busy`; claim results (`InFlight`, `Suppressed`, `Generation`) are
  functions of the guest stream for one vCPU. The decision-30 churn rule (two drops within
  2^20 retired instructions) is counted in retired instructions, so it stays deterministic.
- **Cost when off.** None on the hot path: the choice sits in `tier_up` (cold,
  `#[inline(never)]`) and in the per-run admission. The `slot.hot` test already exists.
- **Cost when on.** Each compile stalls the vCPU. Benchmarks that want steady-state speed
  subtract foreground compile time, which `time_stats` already reports
  (`ForegroundCompileTimer`), or measure after warm-up.
- **Fidelity gaps.** (1) No interpreted window while a compile is in flight, so A is a
  slightly optimistic ceiling of production. (2) Units go through the foreground
  publication path, finalized one at a time, while the worker batches finalization
  (`TIER_FINALIZE_BATCH`), so code layout in memory differs. Both gaps are constant
  between two runs, which is what a before/after comparison needs.
- **Code lifetime.** Unchanged: `Forced` already compiles on the vCPU, calls
  `vm.handle_smc` after the compile and publishes with the generation check; its
  witnesses run in every Machine witness file.
- **Several vCPUs.** Each vCPU's own publications are deterministic. Adoption of a unit
  another vCPU published (`fresh_lookup`, the `machine_published` counter) and a claim that
  meets another vCPU's in-flight compile depend on thread interleaving, so nothing is
  promised across vCPUs. Benchmarks use one vCPU.
- **Code space.** A compile that fails for space leaves the block interpreted for good
  (`Request::Failed`), as `Forced` does. Space depends on reclamation, which runs on backend
  threads; near the code-space limit this is the one host-timing input left. Benchmarks
  run far from it.
- **Size.** About 40-80 product lines: the condition in `tier_up`, `production()`, the
  doc comments, plus witnesses (the `Forced` witnesses rerun with T1 > 1).

**Naming, a sub-choice.**

- **A1, recommended: reuse the existing switch.** `set_tier_up_background(false)` with
  `set_tier_up_after(Some(T1))` compiles Machine blocks inline at T1, as it already does for
  Application, and as the field's own comment says ("Default false: opt-in, so the
  differential/fuzz corpus never depends on *when* the interp→compiled switch lands. Falls
  back to inline tier-up"). This is what decision-27 §2.2 first accepted ("With
  `tier_up_background` off, the Machine dispatcher compiles inline at T1, as Application
  does") before decision-30 §2 narrowed it. No new API. Behaviour change: an embedder that
  sets T1 with background off on a Machine VM gets compiled Machine code where it had the
  interpreter. To keep the interpreter it sets `set_tier_up_after(None)`. Release note and
  a minor version bump.
- **A2: a new explicit switch,** for example
  `Vm::set_machine_tier_up(MachineTierUp::Background | Inline)`, default `Background`. No
  behaviour change, but Machine and Application then mean different things by
  "background off".

### Option B: background compile with deterministic publication

The request still goes to the worker. Each request gets a publication point: the vCPU's step
count at submission plus a lag L (L = 0 means "at the next turn"). At the first turn at or
after that point, the vCPU waits for that request and publishes it; results that finish
earlier are held until their point.

- **Determinism.** As A for one vCPU, provided submission never answers `Busy` because of
  queue occupancy: in this mode the vCPU waits for room instead. Several requests due on
  the same turn publish in submission order, whatever order the worker finished them in.
- **Fidelity.** Better than A: production's codegen path, worker thread and batched
  finalization are used, and L > 0 models compile latency (the vCPU interprets for L steps,
  as production does, and waits only if the worker is slower than that).
- **Cost when off.** None: the hold and the wait live inside the existing
  `machine_inflight()` branch at the top of the turn and inside the cold `drain`.
- **New pieces.** A blocking wait on the backend (a new `Backend` method with a declining
  default, so other backends are unaffected); a core-side list of held results with their
  points (one new piece of state).
- **Code lifetime and interruption.** The wait must run where `drain` runs, inside
  `EngineSection` `TierUpWait` and outside any `ExecutionParticipant` guard; otherwise
  reclamation could wait for this vCPU while the worker waits for code memory. A host stop
  request must end the wait (wait with a timeout and check the exit word); that run then
  loses determinism, and its result stays correct.
- **Several vCPUs and workers.** As A across vCPUs. Several workers (xj-to9.111) are fine,
  because order is fixed by the points, not by completion.
- **Size.** About 200-300 product lines plus witnesses.

### Option C: expose `Delayed(n)` as a public mode

Move `Forced` and `Delayed(n)` out of `test-hooks`, splitting `MachineJitMode` into a public
part and a hidden `Scripted`.

- **Determinism.** Yes: the compile is synchronous and the switch is n eligible turns after
  the first execution.
- **Fidelity.** Poor. Both modes compile every eligible block at its first execution and
  ignore T1, so they compile cold code that production never compiles: much more compile
  time and code space, and a different hot set. A T1-aware `Delayed` would be Option A plus
  a delay counter.
- **Cost when off.** None (exists today).
- **Size.** About 30-60 product lines, but it makes test machinery a public contract.

## Recommendation

**Option A with A1 naming.** It is the smallest change, reuses a synchronous path that every
Machine witness file already exercises (`Forced`), adds nothing to the hot path, and gives
the benchmark cells a fixed switch point now. It also brings back one meaning for
"background off" across Application and Machine. Its fidelity gaps are constant between
runs, so before/after comparisons are clean. Keep one background cell per benchmark as the
production reference.

Move to **B** later if the A cells and the background cells disagree on the direction of a
change (that would mean the gaps matter). B is the right long-term mode if benchmarks must
model compile latency, but it needs a backend wait, a held-results list and careful
interruption handling.

Do not pick **C**: it measures a different workload.

## Consequences

- Positive: benchmark cells become repeatable apart from host noise (cache, frequency), so a
  ±1-2 % change becomes visible.
- Positive (A1): no new public API; one meaning of `set_tier_up_background(false)`.
- Negative (A1): behaviour change for an embedder that runs a Machine VM with T1 set and
  background off; documented in the release note.
- Negative: A's cells are not production's numbers; the background cell stays the reference
  for absolute speed.
- Production defaults do not change: an embedder that turns background on gets exactly
  today's behaviour.

## Witnesses

- The `Forced` Machine witnesses rerun with A at T1 = 1 and T1 = 50: equal guest results and
  step counts to the interpreter (decision-23 §8).
- Determinism: one guest run twice with A gives equal per-unit first-entry steps (a census
  row), and equal compiled-retired counts.
- A Machine VM with background off and T1 = None stays interpreted (no unit compiled).
- A with a code write to a block during its compile (`handle_smc` after the compile) does
  not publish the stale unit, as `Forced` today.

## Trigger to revisit

Benchmarks under A and under background disagreeing on the sign of a change; a need to
model compile latency deterministically (then Option B); multi-vCPU benchmarks.

## Maintainer questions

- **Q1. Option:** A, B or C? Recommended: A.
- **Q2. Naming for A:** A1 (reuse `set_tier_up_background(false)`, amends decision-30 §2
  item 1) or A2 (a new explicit switch)? Recommended: A1.
- **Q3. Benchmark harness:** switch the JIT cells to A and keep one background cell per
  workload as the production reference? Recommended: yes.
