---
id: decision-35
title: 'Profiling surface for embedders: activity cell, counters, event ring, unit metadata, jitdump'
date: '2026-11-30'
status: accepted
---

Proposed 2026-11-30 for the profiling epic xj-jgp (beads xj-jgp.2-.8), at 025cb894. An
embedder accepted a guest-aware profiler design: a sampler thread on its side reads what the
vCPU is running, and a writer exports a timeline and a summary. It asks seven things of
x86jit, and this record answers them (Q1-Q8). It changes no accepted text. No code changes
with this record. Every cost is ASSUMED unless it says MEASURED.

# Profiling surface for embedders: activity cell, counters, event ring, unit metadata, jitdump

Decider: maintainer. Accepted 2026-11-30: Q1-Q8 as recommended, and the five open points
(the one-time `CompiledCode` / `TierUpRequest` break with a minor version bump, the <= 2 %
target with profiling on, always-on backend thread activity cells, the embedder tag range
0xC0-0xFF, the Application dispatcher out of scope).

## Context

### The asks, and what exists at 025cb894

| # | Ask | Today | Gap |
|---|---|---|---|
| 1 | **Activity cell**: per dispatcher turn the guest location (CS:EIP, linear), context (regime, CPL, paging) and engine path (compiled, interpreted with its reason, deferred, device access, outside the run). Opt-in; off cost one untaken branch; read at about 1 kHz by another thread | Nothing. A host profiler sees the same Rust frames for every interpreted guest address | All |
| 2 | **Public counters** replacing the `_for_test` censuses, cut by the embedder into retired-instruction intervals | `MachineJitCounters` (`vm/legacy/compiled.rs:74`, `#[doc(hidden)]`, read by `machine_jit_counters_for_test` `:1493`); its refusal and no-unit rows are counted only with `test-hooks` (`:115-130`, tallied at `:1688` and `:1730`); cold, class and segment censuses (`:1503-1566`, `compiled/segment_census.rs`); `SmcCensus` (`segment_census.rs:94`, 74858160); `relift_diagnostics` (`vm.rs:1794`, `test-hooks`); thread-local probes (`vm/legacy.rs:61`, `:102`). Public: `Vm::time_stats` (`vm.rs:813`, `time_stats.rs:88`). The churn census is being built in xj-to9.112 | Rows exist only in test builds |
| 3 | **Event ring**: tier-up request, publication, retire, release, drops by cause and page | None. `set_code_lifecycle_observer` (`x86jit-cranelift/src/reclamation.rs:84`) delivers Publish, Retire and Release on backend threads | vCPU-side events, retired stamps |
| 4 | **Unit metadata**: linear address, regime, CPL, paging, extent | `CompiledCode` (`x86jit-cranelift/src/lib.rs:3148`): host range, `guest_rip`, kind. A Machine unit's `guest_rip` is its decode IP (`ir.guest_start`), an offset. `MachineBlockKey` (`cache.rs:71`) holds the physical PC, decode IP, flags, extent and CS cache, but the request (`compiled.rs:2991`, `TierUpRequest` `vm.rs:431`) carries only `pc` and the IR | Names are ambiguous under segmentation and paging |
| 5 | **jitdump** beside `PerfMap`, fed by the lifecycle observer, code bodies optional, not pinning code | `PerfMap` (`perfmap.rs:12`) writes `jit_0x<guest_rip>` (`:43-47`) through `set_compiled_code_observer` (`lib.rs:3742`), which sets `retain_observed_code` and pins executable storage for the backend's lifetime | Writer, metadata |
| 6 | **Thread names** for every backend thread; activity for the tier and reclamation threads | The default spawner (`lib.rs:3908-3911`) names every thread `x86jit-tier`: the tier worker (`lib.rs:4078`), the maintenance collector (`reclamation.rs:112`) and deferred reclamation (`reclamation.rs:136`) | Reclamation threads carry the tier's name; no activity |
| 7 | **Experiment knobs**: worker count, optimisation level, injected worker delay | `OptLevel` at construction (`with_opt_level`, `lib.rs:3577`; `X86JIT_OPT_LEVEL` under `environment`, `:3101`). Worker count comes with xj-to9.111. No delay | Delay; a stated runtime-safety rule |

The embedder's constraints: shipped in its default builds behind a runtime switch, off cost
≤ 0.5 %; profiling only reads, guest results identical on and off.

### The turn

`Vcpu::run_dispatch` (`vm/legacy.rs:4081`) is one loop for every dispatch kind, a const
`KIND` (`vm.rs:2418-2421`: Application 0, Real16 alias 1, Machine 2, twenty-bit 3). One
Machine or twenty-bit turn:

1. Top (`:4322`): in a run that compiles, publication of finished background compiles
   (`compiled::drain`, `:4363`), the boundary refresh, the code-drop drain.
2. Block resolution, ending at `let (mut ir, walk) = match resolved` (`:4714`); an `Err` routes
   an exception (`:4722`) and `continue`s.
3. The budget (`:4746`), then the compiled attempt (`:4769`): `machine_progress`
   (`compiled.rs:1613`) only when `KIND == MACHINE_DISPATCH && ctx.ret_stack != 0`. It tests
   E2, the class (`compiled.rs:1676-1713`), then E3-E10 (`:1715-1745`), then the memo slot,
   and returns `None` for the interpreted walk.
4. The compiled fast arm `continue`s (`:4825-4845`). Otherwise the interpreted walk:
   `execute_shared20` (twenty-bit), `execute_paged` or `execute_protected_block`, or
   `execute_block`. The `test-hooks` census tail sits at `:4855` and `:4965`.

Reason names exist today only in test builds: `walk_refusal` (`compiled.rs:226`) and the cold
re-derivation `refusal` (`:2271`), both read-only, name rows from `REFUSAL_NAMES` (`:352`),
`NO_UNIT_NAMES` (`:379`) and `DEFER_CAUSE_NAMES` (`:340`).

### Constraints on our side

- **Dependency boundary.** `x86jit-core` depends on exactly `{iced-x86}`
  (`x86jit-tests/tests/codegen/boundary.rs`). Everything here is `std` atomics, `Arc` and plain
  structs; the jitdump writer lives in `x86jit-cranelift` beside `PerfMap` with no new crate.
- **Guest-agnostic.** Locations, regimes and causes only; no naming of guest software. Names
  for guest code are the embedder's job.
- **Determinism.** Profiling must not change retired counts, block boundaries or compile
  decisions in the Forced and Delayed modes, or any result in any mode (decision-29).
- **Off cost.** The two-profile gate (decision-23: block if a cell is past +0.5 % in both
  release and `perf`) is the check. Two lessons: 74858160's first version was blocked at
  +15 % by per-turn bookkeeping, and landed with the plain interpreter's turn taking no new
  work; 165a2340 kept Real16 paths free by deciding its routing once, at the top of
  `Execution::resolve`, not per instruction.
- **Threads.** The cell is written by the vCPU thread and read by a sampler: no lock and no
  read-modify-write on the vCPU side.

## Decision

### 1. Compile-time feature or runtime switch (Q1)

**Runtime only, no cargo feature.** The embedder ships the code compiled in and switched off,
so that is the configuration our gate must measure; a `profile` feature would let our own gate
measure the other one, and Cargo unifies features across a build graph anyway. The site is
compiled only into the Machine and twenty-bit instantiations (`KIND >= MACHINE_DISPATCH`);
the Application and Real16 alias dispatchers compile it out. If a gate cell fails, the
fallback is a const generic `PROFILE` on those two instantiations, chosen once per run: no
per-turn work off, at the price of code size. Still no feature. The map-keyed censuses (cold
keys, class census, segment-census tuple sets) stay `test-hooks`: they hash per turn and
serve one-off studies.

### 2. The activity cell (Q2)

`ActivityCell`: 64-byte aligned, four `AtomicU64` (two used, two reserved), its own cache
line, never beside the exit word compiled code reads. The embedder creates it and installs an
`Arc` with `Vcpu::set_activity_cell(Option<Arc<ActivityCell>>)` between runs.

| Word | Bits | Content |
|---|---|---|
| 0, location | 0-31 | Linear address of the turn's block (CS base + EIP; real mode (CS << 4) + IP) |
| | 32-47 | CS selector |
| | 48-51 | Walk: shared, direct, paged, protected, checked one-instruction |
| | 56-63 | Generation |
| 1, state | 0-31 | EIP (the decode offset) |
| | 32-39 | Path tag |
| | 40-47 | Reason |
| | 48-50 | Regime: real, big real, V86, protected 16, protected 32 (the segment census's names) |
| | 51-52, 53 | CPL, CR0.PG |
| | 56-63 | Generation |

**Writer:** two `Relaxed` stores, with a run-local `u8` generation incremented per
publication. **Reader:** `ActivityCell::sample() -> Option<ActivitySample>` loads word 0,
word 1, word 0 (`Acquire`) and accepts only when the three generations match and both
word-0 loads are equal; `None` is a torn sample, which the sampler counts and drops. A seqlock
would add a release fence per turn on ARM64, the primary host, and buy nothing a sampler
needs beyond same-turn consistency; one word does not hold selector, EIP and linear.

**Publication point:** one site, right after block resolution (`vm/legacy.rs:4714`, after the
`Err` arm) and before the budget. Block, walk and context are known there. In a run that
compiles, the provisional tag is `Compiled`; otherwise `Interpreted` with reason
`InterpreterOnly`. When `machine_progress` returns `None`, a second guarded site on the
interpreted arm (beside today's `census` line, `:4855`) rewrites word 1 with `Interpreted` and
the reason from the cold read-only derivation (`walk_refusal`, `refusal`, the memo slot's
`held`), which moves from `test-hooks` to always-compiled cold code. Cold paths set and
restore their own tag: `Deferred` with its cause on a DEFER suffix, `Lift` on a cache-miss
lift, `CodeDrain` for the drains at the turn's top, `Delivery` in exception and interrupt
routing, `DeviceAccess` around `devices.access` (`:4271`), and `Outside` on every return from
the run.

| Tag | Value | Reason byte |
|---|---|---|
| `Outside` | 0 | — |
| `Compiled` | 1 | — |
| `Interpreted` | 2 | 0 `InterpreterOnly` (no backend, Machine compile not requested, a twenty-bit or 80286 model); 1-20 the refusal rows + 1; 32-39 the no-unit rows |
| `Deferred` | 3 | defer cause |
| `Lift`, `CodeDrain`, `Delivery`, `DeviceAccess` | 4-7 | — |
| Embedder | 0xC0-0xFF | embedder's; written with `ActivityCell::publish_embedder` from the vCPU thread between runs (halted, scheduler, device work outside a run) |

Limits, stated: compiled chains (decision-31) are charged to the turn's first unit; generated
code does not change; a paged walk's TLB fills are part of its `Interpreted` turn.

**Off cost:** one predictable untaken branch per turn on a run-local `Option<&ActivityCell>`
hoisted once per run (165a2340's pattern), plus one on the interpreted arm of a run that
compiles. No store, no counter. **On cost** (ASSUMED): two stores per turn, plus the cold
re-derivation on interpreted turns (tens of host instructions; E2's `walk_refusal` scans the
block's ops). Target ≤ 2 % on the gate cells. If the re-derivation dominates, a coarse mode
publishes "refused" or "no unit" without the row.

### 3. Counters (Q3)

**One snapshot struct per side, read between runs; named rows for indexed arrays.**

- `Vcpu::profile_counters(&self) -> ProfileCounters` (`#[non_exhaustive]`, cumulative,
  monotonic, with the vCPU's retired count in the snapshot). The embedder cuts intervals by
  differencing snapshots at slice ends. Read on the vCPU's own thread: plain integers, no
  atomics. Contents: turns and retired by path tag; the `MachineJitCounters` fields counted
  unconditionally today (compiled, entries, compiled retired, continues, stops, defers,
  chained, chain ends, defer causes); refusal and no-unit rows with their retired; `SmcCensus`'s
  scalar counts; relifts by `ReliftCause` (`vm/legacy/diag.rs:85`); code drops by cause; and
  the churn rows of xj-to9.112, which land here directly rather than as another census.
- `JitBackend::profile_counters()` from the backend's existing atomics: requests, completions,
  failures, publications, retires, releases, queue depth. `TimeStats` stays as it is.

Rows that cost per turn (refusals, no-unit) are counted when profiling counters are on, by the
same guarded interpreted-arm site as the cell, so the derivation runs once for both. A row's
retired is added at the next turn's publication from the retired delta, so no third branch
follows the walk. Relift, SMC-hint and drop counts sit on cold paths behind the same flag.

**Migration.** `test-hooks` stays a superset: it switches profiling counters on for every vCPU
and keeps the map-keyed censuses. `machine_jit_counters_for_test` and the census readers keep
their signatures until their witnesses read `ProfileCounters`; then the overlapping
`_for_test` readers become thin wrappers or go.

### 4. Event ring (Q4)

**Per vCPU, fixed 32-byte records, drop newest on overflow.** `Vcpu::drain_profile_events`
moves records out between runs. Record: retired stamp (u64), kind (u8), cause (u8), regime,
CPL and PG (u8), a reserved byte, linear (u32), physical frame (u32), extent or count (u32),
unit generation (u64). Kinds: tier-up request (cold, where `machine_progress` issues it),
publication (at `compiled::drain`), compile failure seen at drain, demotion, code drop (cause
and page), SMC-hint retain and release, proof-map drop (relift cause). Retire and release
happen on backend threads, off any vCPU timeline: they stay with the lifecycle observer, which
the embedder stamps with host time. Frequent events (TLB generation advances, CR3 loads) stay
counters. Capacity is set at enable (default 4,096 records, 128 KiB) and allocated then, never
on a turn. On overflow the newest record is dropped and a per-kind lost count rises: the
counters still carry totals, the slice's first events (causes) survive, and a push is a
bounds check and a store. Format version `PROFILE_EVENT_VERSION = 1`.

### 5. Unit metadata and jitdump (Q5)

**Metadata travels with the request and is copied at publication.** The core computes a
`GuestUnit` from the Machine key at the request (`compiled.rs:2991`) and at foreground
materialization (`vm.rs:416`): linear address (CS base + decode IP), decode IP, physical PC,
`MachineContext` (regime, CPL, PG, widths), guest length, instruction count. `TierUpRequest`
carries it; the backend copies it into `CompiledCode`, which becomes `#[non_exhaustive]` in the
same change (one break; minor version bump). Application units carry `context: None` and their
RIP. `GuestUnit::symbol()` formats `<regime> r<cpl>[ pg] 0x<linear>` (for example
`pm32 r3 0x00412f40`); Application names stay `jit_0x<rip>`. `PerfMap` uses it too.

**`Jitdump<W: Write + Send>`** in `x86jit-cranelift/src/jitdump.rs`, like `PerfMap` with no
file or environment access: the embedder supplies the sink, the timestamp source and the pid.
Format: the jitdump format version 1 (header magic `JiTD`, host `e_machine`), one
`JIT_CODE_LOAD` per Publish with the `GuestUnit` name, `code_index` = the unit's generation,
and `JIT_CODE_CLOSE` at drop. Code bytes: **zero-filled by default**, the true host length
kept so address ranges stay right; copied at Publish when the embedder opts in. Publish runs
on the compiling thread after registration, and one generation's notifications are ordered,
so Release cannot overtake the copy (`reclamation.rs:72-83`). Retire and Release write no
record: jitdump has no unload record, and a later load at the same address supersedes by
timestamp. It is fed by `Jitdump::record(&self, CodeLifecycleEvent)` from the embedder's
lifecycle observer, so code storage is never pinned. The embedder checks its host profiler's
handling of zero bodies.

### 6. Threads (Q6)

**Role names, and backend activity cells that are always on.** The default spawner names by
role: `x86jit-tier-<n>` (numbered with xj-to9.111), `x86jit-reclaim` (`reclamation.rs:112`),
`x86jit-teardown` (`:136`), all within the shortest host thread-name limit (15 bytes). A new
`set_worker_spawner_with_role(Fn(WorkerRole, Task))` passes the role to a custom spawner;
`set_worker_spawner` stays. `JitBackend::thread_activity()` returns one generation-checked
cell per backend thread: idle, compiling (unit linear, regime, block or region), publishing,
reclaiming (units pending). A state changes per batch or unit, each costing tens of
microseconds or more, so two relaxed stores are noise and no switch is needed.

### 7. Experiment knobs (Q7)

| Knob | When | Why |
|---|---|---|
| Worker count | Setup only (construction option, xj-to9.111) | Resizing a live pool adds lifecycle states for nothing an A/B run needs |
| Optimisation level | Setup only (`with_opt_level`) | Baked into the Cranelift ISA flags |
| Injected worker delay | Any time: an atomic nanosecond count the worker reads before each batch | Host timing only |

None changes guest results: background tier-up already depends on host timing, and only the
compiled share moves. Synchronous compilation stays the test-only Forced mode: it is a
witness mode, and a production copy would add a mode to every witness. The delay is
experimental (§8).

### 8. Stability (Q8)

| Stable: changes need a minor version and an amendment here | Unstable: may change in any release |
|---|---|
| `ActivityCell` and `ActivitySample` accessors; tag values (`#[non_exhaustive]`, tags may be added); the embedder tag range | The raw word layout (private; read through `sample`) |
| `ProfileCounters` and the backend snapshot's named fields (`#[non_exhaustive]`) | Reason numbering and every name table (refusal, no-unit, defer, drop, relift causes): they follow the entry conditions decisions change. Read rows by name |
| `ProfileEvent` layout and its version | Rows of indexed arrays |
| `GuestUnit` fields (`#[non_exhaustive]`); jitdump format version 1 | Symbol text after the regime prefix |
| Thread name prefix `x86jit-` and the role names | Experiment knobs; everything `test-hooks` |

### 9. Determinism invariants

1. Profiling writes only profile state: the cells, the vCPU's profile counters, the ring. Never
   `CpuState`, `jit_abi`, guest memory, the translation cache, memo slots, proofs, budgets or
   the exit word.
2. The cold derivations take `&self`, as `refusal` does today: no TLB fill, no lift, no key
   hashing into the memo.
3. No allocation on a turn.
4. Generated code is identical on and off.
5. Retired counts, results, and in the Forced and Delayed modes block boundaries and compile
   decisions are identical on and off. Background mode keeps its results; its compiled share
   varies as it already does.

### 10. Stages and witnesses

Shared witnesses: **W-off**, the two-profile campaign (`scripts/perf-campaign.sh`, every
`real16_loops` cell, the twenty-bit paths reported) and, in both profiles, `machine32_loops`
`-bg` register, memory and callret for flat32, protected16, real16 and paged-v86, plus
`machine_checked_timer` big real and V86: none past +0.5 %. **W-det**, the
`machine_determinism` guest and the `machine_j1_lockstep`, `machine_j34_paged` and
`machine_real_mode` programs in every decision-30 §10 mode on x86-64 and ARM64, run with
profiling off and fully on: equal results, `CpuState`, RAM hash and retired, and in Forced and
Delayed equal `MachineJitCounters`.

| Bead | Content | Done when |
|---|---|---|
| **xj-jgp.2** | Cell, publication site, cold tags, reason derivation out of `test-hooks` | W-off; W-det; **W-cell**: a writer thread publishes 10^7 turns with n encoded in both words while a reader samples for at most 2 s, every accepted sample is one turn's, on x86-64 and ARM64; **W-agree**: under `test-hooks` every published reason equals the census row of its turn; on cost MEASURED and recorded in `performance.md` |
| **xj-jgp.3** | `ProfileCounters`, backend snapshot, rows under the flag, xj-to9.112's rows | W-off; W-det; the census witnesses pass reading `ProfileCounters`; a default build and a `test-hooks` build count equal rows on one guest |
| **xj-jgp.4** | `GuestUnit` through `TierUpRequest` into `CompiledCode`; `symbol()` | Every unit published in the J1-J5 witnesses has linear = CS base + decode IP and its IR's context; format unit tests |
| **xj-jgp.5** | `Jitdump` | Golden header and record bytes; zero bodies by default; with only the lifecycle observer installed, a churn guest releases units (release count > 0) |
| **xj-jgp.6** | Ring | Publication records equal the publication counter when nothing overflows; equal record streams on two Forced runs; an overflow test shows drop-newest and lost counts |
| **xj-jgp.7** | Role names; backend activity cells | Names read back on both CI hosts; a tier-up test sees idle → compiling → idle |
| **xj-jgp.8** | Delay knob; worker count and opt level as construction options | W-det with delay 0 and 1 ms; a latency probe moves with the delay |

Order: .2 and .3 together (one interpreted-arm site), then .4 before .5, then .6, .7, .8.

## Maintainer questions

| # | Question | Options | Recommendation |
|---|---|---|---|
| Q1 | How is profiling switched? | (a) cargo feature; (b) runtime only; (c) feature plus runtime | **(b)**. Our gate measures what ships; fallback is a per-run const generic, not a feature |
| Q2 | Cell layout and publication | (a) two generation-tagged words, one site after resolution plus the interpreted arm; (b) seqlock; (c) one word; reason: (i) cold re-derivation when on, (ii) a byte stored at every refusal, (iii) none | **(a)** with **(i)**: off cost one branch per turn (two on an interpreted turn of a compiling run), no fence |
| Q3 | Counters | (a) one snapshot struct per side with named rows; (b) a registry of named counters; (c) keep `test-hooks` | **(a)**, with `test-hooks` as a superset |
| Q4 | Ring | Records (a) fixed 32 bytes, (b) variable; overflow (a) drop newest, (b) overwrite oldest, (c) grow | **(a)/(a)**, per vCPU; retire and release stay with the lifecycle observer |
| Q5 | Metadata and jitdump | (a) `GuestUnit` in the request and in a `#[non_exhaustive]` `CompiledCode`; (b) a side table by host address; (c) name text only. Bodies: zero by default or copied | **(a)**, zero bodies by default, fed by the lifecycle observer |
| Q6 | Threads | (a) role names and always-on backend cells; (b) opt-in cells; (c) names only | **(a)** |
| Q7 | Knobs | Delay at run time; worker count and opt level at setup; synchronous compilation (a) stays test-only, (b) public | As in §7, **(a)** |
| Q8 | Stability | As §8 | **As §8** |

## Consequences

- An embedder can say which guest code runs on which engine path and why, from a sampler
  thread, and name compiled code for a host profiler without pinning code storage.
- The refusal and no-unit derivations move from `test-hooks` into ordinary cold code; their
  name tables become a documented, unstable surface. `CompiledCode` and `TierUpRequest` gain
  a field each (one minor-version break).
- Every later change to the dispatcher's turn carries the activity site; the gate keeps it
  honest.
- Revisit if W-off fails with the hoisted branch (switch to the const generic), if the on cost
  passes 2 % (coarse mode), or if an embedder needs the Application dispatcher profiled.
