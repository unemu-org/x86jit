---
id: doc-2
title: 'Commands'
type: guide
created_date: '2026-07-06 11:25'
---

# Commands

Everyday commands for this project. Keep this file **flat and copy-pasteable** — agents and humans both grep it.

All commands assume you're inside the devShell (`nix develop`, or auto-loaded via direnv). See [`dev-setup.md`](dev-setup.md).

## Build / run / test

```sh
cargo build                      # whole workspace
cargo build -p x86jit-core       # single crate
cargo test                       # all tests (unit + integration)
cargo nextest run                # faster test runner (shipped in the devShell)
cargo run -p <bin>               # once a binary target exists
```

The JIT backend is behind a default feature `jit` on `x86jit-cranelift`:

```sh
cargo build -p x86jit-cranelift                       # with JIT (default)
cargo build -p x86jit-cranelift --no-default-features # core-only, no cranelift pulled
```

The Unicorn differential oracle is behind the `unicorn` feature on `x86jit-tests`
(off by default; links nixpkgs `libunicorn` via pkg-config — needs the devShell):

```sh
cargo nextest run                                     # default: no native deps
nix develop -c cargo nextest run -p x86jit-tests --features unicorn   # interp-vs-Unicorn diff
# capture a snippet into a permanent .ron vector (Unicorn is the oracle):
nix develop -c cargo run -p x86jit-tests --features unicorn --bin capture -- \
  --bytes <hex> --init "rax=0x..,rbx=.." --name <id> --tags <a,b> --out x86jit-tests/vectors/<cat>/
```

⚠️ Don't pass `--all-features` outside the devShell — it enables `unicorn`, whose
sys crate needs `libclang` + `pkg-config unicorn` (provided by `nix develop`).

## The real-program ladder (unemulinux)

The corpus here validates *what is lifted*. What real software trips over is the
ladder — busybox, sqlite, CPython, the Go servers, caddy — and since the split it
runs in `unemulinux`, a separate repository. `scripts/ladder.sh`
drives it from here:

```sh
scripts/ladder.sh                     # smoke subset vs the working tree (~30 s)
scripts/ladder.sh --full              # the whole ladder (~10 min)
scripts/ladder.sh --rev HEAD~5        # a specific revision, in a detached worktree
scripts/ladder.sh --full -- -E 'test(caddy)'   # extra nextest args after --
```

It needs a sibling `../unemulinux` checkout (or `UNEMULINUX_DIR`). Without one it
exits **2**, not 0 — "the ladder did not run" must never look like "the ladder
passed". The `--if-present` form, used by the pre-push hook, downgrades that to a
printed skip.

The smoke subset is one static musl program, one dynamic glibc program, one Go binary
and one busybox applet — four different failure classes. It is **not** the ladder:
sqlite, lua, CPython, djpeg, caddy, the OCI rungs and the threading paths are all
outside it, and the script says so every time it finishes.

`--rev` pins the *recompiler*; the userland is always the working tree next door, so
a harness change and the engine change it exercises can be tested together.

## Bounded code-memory campaigns

Run one binary at a time on shared hosts, with one parent test thread and a
180-second command timeout. Isolated children use two libtest threads, keeping
the active parent and child to at most six threads. Normal stress cases have
fixed iteration limits, an 80-second cooperative deadline and a 90-second
subprocess watchdog, allowing margin for loaded CI containers. Each workload
uses at most four child-process threads, including the idle libtest driver and
backend compiler/maintenance threads. Watchdog parents only poll. No native
platform result is implied by a cross-check. The design doc records measured
and missing coverage.

```sh
# A separate target directory keeps these builds apart from other workspace builds.
export CARGO_TARGET_DIR="${TMPDIR:-/tmp}/x86jit-code-memory-target" RUSTC_WRAPPER= CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=2
timeout 180 nice -n 10 cargo --offline test -p x86jit-cranelift --test code_memory_stress -- --test-threads 1 --nocapture
timeout 180 nice -n 10 cargo --offline test -p x86jit-cranelift --test code_memory_fault_stress -- --test-threads 1 --nocapture
timeout 180 nice -n 10 cargo --offline test -p x86jit-cranelift --lib -- --test-threads 1
timeout 180 nice -n 10 cargo --offline test -p x86jit-cranelift --test code_memory_bound -- --test-threads 1
timeout 180 nice -n 10 cargo --offline test -p x86jit-tests --test memory --features unicorn region_fault_state:: -- --test-threads 1
# Optional packed-storage bound (100,000 units; ignored with the soak):
timeout 180 nice -n 10 cargo --offline test -p x86jit-cranelift --test code_memory_bound hundred_thousand_units_have_bounded_mappings_and_residency -- --ignored --exact --test-threads 1 --nocapture
# Optional longer soak: 2048 cycles, at most four child threads, 120s watchdog.
timeout 180 nice -n 10 cargo --offline test -p x86jit-cranelift --test code_memory_stress dense_reclamation_soak -- --ignored --exact --test-threads 1 --nocapture
```

**CI notes (READ):** the workspace nextest gate discovers the stress binaries on
native Linux x86-64 and arm64 runners. `.config/nextest.toml` puts the stress,
fault-stress and bound binaries plus isolated library campaigns in a group with
`max-threads = 1`. Each selected test reserves `num-test-threads` globally, so
other workspace tests cannot run alongside it. The soak and 100,000-unit bound
remain ignored; the heavy tier runs them (§ Test tiers). The latter took 40.88 seconds alone on macOS arm64 in debug;
normal gates retain the 512-unit bound.
The library alias-relocation campaign is enabled only on Linux/FreeBSD and uses
the real executable aliases, finalization and per-allocation retirement. FreeBSD
cross jobs compile the stress and signal paths but cannot exercise mappings,
backing discard, instruction visibility or signal delivery. There is no native
FreeBSD CI runner. macOS runtime validation remains a separate native gate.

## Release-profile runs

`cargo nextest run` builds the **dev** profile, so every test exercises the engine at
`opt-level 0`. A defect that only appears under optimization is invisible to all of
them — task-223 was exactly that, and its regression test passed under `cargo test`
while failing under `cargo test --release` on the same tree.

```sh
cargo nextest run --release --features unicorn -E 'not binary(fuzz_robustness)'
cargo nextest run --release -p x86jit-tests -E '(binary(codegen) & test(/^jit::/)) or (binary(differential) & test(/^differential::/))'
```

CI runs a narrower form (the second line plus the corpus, smc, mt and host-fault
recovery binaries; see `scripts/ci-gate.sh` and `.github/workflows/ci.yml`); the full release run is a local
check worth doing before a release or after touching the softfloat and codegen paths.

## Copy census

The interpreter walk is compiled once per const-parameter combination of its
dispatchers (`x86jit-core/src/interp/walk_copies.rs`), so one new parameter can
double the copies without a test failing. `scripts/copy-census.py` builds the
release rlib of x86jit-core (default features), counts the `walk_copies::mN::block`,
`instruction` and `child` copies and the `run_dispatch` copies with their text
bytes, and the text of the largest codegen unit, and compares them with
`scripts/copy-census-budget.txt` (measurement + 10 %, per target triple; the
script's docstring says why per target and which symbols are counted).

```sh
python3 -B scripts/copy-census.py                                    # host target
python3 -B scripts/copy-census.py --target x86_64-unknown-linux-gnu  # a cross build, no linker needed
python3 -B scripts/copy-census.py --update [--target <triple>]       # after an intended growth
```

Exit 1 names each metric over its budget; a target without a budget only warns.
The unit tests are in `scripts/tests/test_copy_census.py`.

## Generated-unit digest

`x86jit-tests/tests/legacy/machine_unit_digest.rs` runs a fixed corpus of Machine
programs (the J1 lockstep programs and seeded `machine_random` guests: Flat32,
Segmented, Direct, Checked and V86, paged and not, CPL 0 and 3, 80386 and Intel486)
under Forced mode and hashes every generated unit: its CLIF and its machine code,
normalized by `JitBackend::set_unit_digest_observer` (placeholder host addresses, a
fixed target of the host architecture). It compares one line per unit with
`x86jit-tests/tests/legacy/machine_unit_digest/<arch>.txt`. A refactor that must not
change generated code passes as is; an intended change fails naming the units, and
is blessed on each architecture that has a file:

```sh
X86JIT_BLESS_DIGEST=1 cargo nextest run -p x86jit-tests --test legacy machine_unit_digest
X86JIT_DIGEST_DUMP=/tmp/units cargo nextest run -p x86jit-tests --test legacy machine_unit_digest  # each unit's CLIF, to diff two trees
```

An architecture without a file skips the comparison with a message. The workflow
`bless unit digest` (`.github/workflows/bless-digest.yml`, run by hand) blesses on the
x86-64 and aarch64 Linux runners and uploads each file as an artifact:

```sh
gh workflow run bless-digest.yml -R unemu-org/x86jit --ref <branch>
gh run download <run> -R unemu-org/x86jit -D /tmp/digest   # unit-digest-x86_64/, unit-digest-aarch64/
```

Review the diff of named units, then commit the files.

## Structural lift-effect audit

`cargo nextest run -p x86jit-tests --test codegen lift_effects --test-threads 6`
classifies each successfully lifted canonical register/memory form as empty,
constant-only or effectful, splitting IR at `InsnStart` and excluding the probe's
appended RET. It uses the compat map's scope in Long64, Compat32 and Real16, plus
the historically silent CET/prefetch/FEMMS/RDTSC forms outside that map's CPUID
generations. It checks effects independently of the fuzzer-coverage ratchet and
execution-tier agreement. Loads that can fault and typed state/fence operations
are effectful; address arithmetic alone cannot hide a constant memory store.

The allowance list in `x86jit-tests/tests/codegen/lift_effects.rs` cites instruction pages in
the pinned Intel SDM. Empty allowances cover NOP, PAUSE, CET markers with CET
disabled and prefetch hints. Immediate MOV is the constant-only allowance: its
written value must match the encoded immediate. It does have an architectural
effect; the allowance permits that specified constant write, never an empty MOV.
Template XCHG-accumulator self exchanges can encode as NOP, so the audit checks
the decoded mnemonic of each instruction, including both parts of waiting x87
encodings.

`x86jit-tests/compat/lift-effect-defects.json` holds `{ "mnemonic": "...",
"bead": "xj-..." }` waivers. It is currently empty: explicit fences, EMMS/FEMMS,
WAIT, MXCSR loads/stores and RDTSC all emit effectful IR. RDTSC samples an
embedder-provided source at runtime; without one, its documented default remains
constant. This structural audit cannot validate the runtime source's progression.
The Rust test rejects duplicate, overlapping and no-longer-silent waivers in CI.
`python3 -B scripts/check-lift-effect-defects.py` additionally requires each
waived bead to be `open` or `in_progress`; closed/Done, unknown, missing or
unreadable beads fail. The `lift-effect-defects` pre-push hook runs this guard
where the bead database is available. An empty list needs no `bd` process. CI has
no bead database: it runs the Rust audit and Python tests with stubbed bead
responses, including a closed-task negative control.

### Verifying the ARM push lane

The existing workflow already runs the full matrix on code pushes (including
`ci/*`) and pull requests; dispatch always runs it. Docs-only diffs skip the test
matrix, and main can reuse an identical commit's earlier successful full run.
The three ARM shards include `codegen::{jit,superblock}`, all `threads` modules
(including `mt`, `tso`, fences and atomic-store coherence), ISA x87/FP and
differential suites. New litmus tests join automatically when their module lands.

To measure and negative-control the hosted lane, the supervisor adds a temporary
test to `x86jit-tests/tests/codegen/main.rs` on an authorized `ci/*` push:

```rust
#[test]
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn arm_ci_negative_control() {
    panic!("ARM CI negative control");
}
```

Record the run URL, SHA, cache hits, and elapsed time from run start to `gate`
completion, plus each ARM shard's duration. `gh run view <run-id> --json jobs`
provides job start/completion times and conclusions. Verify the shard containing
this test and `gate` both fail, remove the temporary test, push again, and record
the successful run and its timings. No hosted timing or hosted failure result is
claimed by local checks; both require these supervisor runs. The cross-repository
ladder is a separate CI concern.

## Randomized Machine lockstep

`x86jit-tests/tests/legacy/machine_random.rs` runs generated guests (real and big real,
protected, paged and V86) interpreted and compiled, with embedder steps between the calls,
and compares the whole state after every call. The interpreted side is a reference run
(`Vm::set_reference_mode_for_test`, as in `machine_j1_lockstep.rs`): every interpreter
cache that memoizes across instructions is off (`x86jit-core/src/vm/legacy/reference.rs`
lists them), so a stale entry in one cannot agree with itself on both sides. The fast tier runs a few seeds per class; a
long run is a release run with a seed count, one process per range. Run it also with
`CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true` (and its own `CARGO_TARGET_DIR`): some
defects fail only an assertion, the same in both runs.

```sh
X86JIT_MACHINE_RANDOM_START=0 X86JIT_MACHINE_RANDOM_SEEDS=250 \
  cargo nextest run --release -p x86jit-tests --test legacy machine_random --success-output final
# one seed again, reduced to the calls, edits and instructions that still fail
X86JIT_MACHINE_RANDOM_START=54 X86JIT_MACHINE_RANDOM_SEEDS=1 X86JIT_MACHINE_RANDOM_MINIMIZE=1 \
  cargo nextest run --release -p x86jit-tests --test legacy machine_random::protected_and_segmented
```

## AVX/VEX differential fuzz (`cargo xfuzz`)

```sh
cargo xfuzz --secs 60                  # register operands (the historical campaign)
cargo xfuzz --mem --secs 60            # the same programs with MEMORY source operands
cargo xfuzz --mem --seed 206           # replay exactly one program
cargo xfuzz --list                     # every op, grouped by family
```

`--mem` (task-325) rewrites each memory-capable VEX op to take its last source from
memory, over a two-page region so an operand can be 32-byte aligned, arbitrarily
unaligned, or straddling a page boundary. It is the only leg that can falsify
memory-source decoding, effective-address computation and load width — the register
campaign counts an op covered on the strength of its register form alone.

Expect `UnknownInstruction` findings from it: those are memory forms the lifter does not
have, the same set the coverage map reports as `reg_only`. A **wrong result** with no
trap is the interesting kind.

## Typecheck / lint / format

```sh
cargo check --workspace --target aarch64-unknown-linux-gnu --tests   # cross-target guard
cargo check --locked --workspace --tests --target aarch64-unknown-freebsd
cargo check --locked --workspace --tests --target x86_64-unknown-freebsd
cargo clippy --all-targets -- -D warnings                 # default features (no native deps)
nix develop -c cargo clippy -p x86jit-tests --features unicorn --all-targets -- -D warnings
cargo fmt --all                  # write
cargo fmt --all -- --check       # verify (CI)
```

## Nix

```sh
nix develop                      # enter devShell (toolchain + nextest)
nix flake check                  # evaluate flake outputs
nix build                        # build the package output
nix flake metadata               # inspect resolved inputs / lock
```

## Pre-commit

```sh
pre-commit install --install-hooks                  # one-time, per clone (pre-commit + pre-push)
pre-commit run --all-files                          # run active hooks
pre-commit run --all-files --hook-stage manual      # include staged-as-manual hooks
```

Stages: **pre-commit** = hygiene + `cargo fmt --check`; **pre-push** = `cargo clippy -D warnings`
+ the **workspace** aarch64 cross-target check + the perf gate.

That cross-check is `--workspace` for a reason worth keeping: it ran `-p x86jit-cranelift`
alone until 2026-08-14, so it never saw `x86jit-tests`, where four files imported the
`cfg(target_arch = "x86_64")` native oracle unconditionally. The first execution of the
aarch64 CI lane failed to compile the crate; the narrow guard had been green throughout.
Anything host-specific in a test file is invisible to a guard scoped to one crate.

## Performance (bench + regression gate)

Always `--release` (debug timings are meaningless). See [`design/`] and `bench/README.md`.

```sh
cargo run -p x86jit-bench --release -- record        # measure HEAD; write bench/history/<sha>.json,
                                                     # bench/baseline.json, backlog/docs/performance.md
cargo run -p x86jit-bench --release -- gate          # compare HEAD vs baseline; exit 1 on >10% regression
cargo run -p x86jit-bench --release -- compare A B    # delta table between two records
```

The **pre-push perf gate** (`scripts/perf-gate.sh`) blocks a push whose interpreter or JIT time
regresses more than `X86JIT_PERF_THRESHOLD` percent (default 10) vs `bench/baseline.json`:

```sh
X86JIT_ALLOW_PERF_REGRESSION=1 git push              # override an intended/accepted regression
cargo run -p x86jit-bench --release -- record        # then accept it as the new baseline + commit
git add bench/baseline.json backlog/docs/performance.md bench/history/
```

The gate skips when there's no baseline (fresh clone) or the host differs (timings aren't comparable
across machines). `performance.md` (Backlog.md doc-21) shows each snapshot's Δ vs the prior baseline.

### Performance campaign (decision-23)

`scripts/perf-campaign.sh` measures the decision-23 performance requirement: host instructions
per guest step of `real16_loops` on all 16 workloads × 9 paths, and the counted store probe,
base against candidate, in two build profiles, and gives the two-profile verdict. Run it in
the dev shell at default QoS.

```sh
nix develop --command scripts/perf-campaign.sh origin/main          # candidate = this working tree
nix develop --command scripts/perf-campaign.sh cf32ec2e f14e9d1c    # two commits
scripts/perf-campaign.sh --profile perf BASE CAND                   # one profile only, for exploration
scripts/perf-campaign.sh --profile release --processes 10 BASE CAND # the shipped profile, 10 processes
scripts/perf-campaign.sh --build-only BASE                          # fill the cache only
scripts/perf-campaign.sh --build-qos background BASE                # builds on lowered priority
scripts/perf-campaign.sh --prebuilt DIR BASE CAND                   # measure prebuilt binaries only
scripts/perf-campaign.sh --advisory-label x86-64 BASE CAND          # advisory verdict; problems still fail
scripts/perf-campaign.sh --counter cachegrind --advisory-label x86-64 BASE CAND # Linux x86-64, software Ir
python3 scripts/perf_campaign.py analyze <out>/perf/raw             # analyse kept raw data again
python3 scripts/perf_campaign.py combine release=<out>/release/analysis.json perf=<out>/perf/analysis.json
python3 scripts/perf_campaign.py summary <out>                      # the verdict as Markdown (CI job summary)
python3 scripts/perf_campaign.py counter-check                      # exit 0 when the host counter counts
```

What it does:

- **Profiles.** By default (`--profiles release,perf`) both sides are built and measured in the
  default release profile and in the `perf` profile, all builds first, then one profile's
  measuring after the other. `--profile NAME` runs one profile alone; its verdict is that
  profile's own.
- **Builds** each side and profile with `cargo build --locked --profile <profile> -p x86jit-bench
  --example real16_loops --example interpreter_store_probe`, `RUSTC_WRAPPER=` and
  `CARGO_INCREMENTAL=0`. Every build the campaign needs (up to four: base and candidate ×
  release and `perf`; one per profile when both sides are the same commit) runs at the same
  time, each in its own slot, `<cache>/src-<side>-<profile>` for the source and
  `<cache>/target-<side>-<profile>` for cargo's target directory, so no build waits for
  cargo's lock on another's target directory. A slot's target directory is kept, so its
  dependencies stay built for the next campaign; the workspace crates are rebuilt every time.
  `CARGO_BUILD_JOBS` is `--jobs`, else the CPU count divided by the number of builds at once,
  rounded up. The builds run at default priority (`--build-qos default`), the supervisor's
  normal choice; `--build-qos background` puts them under `taskpolicy -c background` on macOS
  (efficiency cores only, several times slower) or `nice -n 19` elsewhere, for a machine
  that other work shares. The measuring starts only after every build has finished. A commit
  is built from `git archive`; a working tree from a copy of its tracked and untracked, not
  ignored, files. A clean working tree counts as its HEAD commit.
- **Caches** the binaries of every commit under `<cache>/bin/<commit>-<profile>-<toolchain>`, so
  a `main` commit used as the base is built once. The cache is `--cache DIR`, else
  `$X86JIT_PERF_CACHE`, else `$TMPDIR/x86jit-perf-cache`; it also holds the slots and a lock
  that lets one campaign build at a time (a campaign whose sides are all cached does not
  take it). Working-tree binaries are not cached; they are kept in the run directory. A cache
  from before the slots keeps its `bin/` entries, which are found as before; its shared
  `target/` and `src/` directories are removed at the next build.
- **Measure only.** `--prebuilt DIR BASE CAND` builds nothing and needs no cargo: it measures
  `DIR/base-<profile>/` against `DIR/candidate-<profile>/`, each holding `real16_loops`,
  `interpreter_store_probe` and the `meta.txt` of their build, whose `source=` and `profile=`
  must match BASE, CAND and the profile. BASE and CAND are only names here. The CI measuring
  job runs it.
- **The `perf` profile** (workspace `Cargo.toml`) is release with `codegen-units = 1` for
  `x86jit-core` and `x86jit-bench`. A commit from before the profile gets the same profile on the
  cargo command line. Base binaries are cached per profile.
- **The store probe** is the bench example `interpreter_store_probe`, which prints host
  instructions per store (macOS and Linux) as its sixth column; nothing is patched into the tree. For a
  commit from before that column, the script builds this checkout's copy of the example in its
  place and records that in the binaries' `meta.txt`.
- **Measures** with address-space randomization off for every process: on macOS through
  `posix_spawn` with `_POSIX_SPAWN_DISABLE_ASLR`, on Linux through `setarch -R`. Each process runs
  one workload, three rounds over all paths (`real16_loops DIVISOR 3 WORKLOAD`), and reports
  the median of its rounds; `straight-line` runs seven rounds, because its measured run is short
  (about 90000 steps) and one perturbed round moves it by 1–5 %. Three processes
  per cell and side by default (`--processes`, 3–5), four processes at once (`--parallel`), the two
  sides interleaved and alternating order. The store probe runs its 8 cells (width 8 and 32, single
  and crossing, recovery off and on) with 200000 iterations, the same number of processes.
- **Divisors.** Each workload's step count and warm-up are divided by 8, except `straight-line`,
  which runs at 1: its run grows with the divisor (one warm-up and three measured passes per
  unit). Each divisor was validated against divisor 1 on one binary with
  `python3 scripts/perf_campaign.py validate-divisors --bin DIR --out DIR`, which runs every
  workload at divisor 1 and at each candidate divisor and reports, per workload, the largest
  change of a path's median of processes; a divisor is kept when that change stays within the
  process-to-process spread. The replays in `performance.md` § "Short campaign protocol" check
  the deltas, not only the values, against recorded campaigns at divisor 1.
- **Reports**, per profile in `<out>/<profile>/`: `report.txt` (the per-cell change table, the
  path means, the store probe, the spread within a side, cells with two modes and the profile's
  own verdict), `analysis.json`, `cells.csv` and the raw per-process files in `raw/`; and in
  `<out>/` the two-profile verdict, `combined.txt` and `combined.json`. `--out DIR` defaults to
  `<cache>/runs/<time>-<base>-<cand>`.
  A cell's value is the median over processes of each process's in-run value; the path mean is
  the geometric mean of a path's cells on each side.
- **Gate, per profile:** a cell or store-probe cell is over when its change exceeds +0.5 %
  (`--gate`). The step, retired-instruction and warm-up counts must be equal across all
  processes of both sides. The bimodal rule of decision-23 is the fallback, applied within each
  profile before the combination: a cell in which a side's values still form two modes is
  compared on like modes, and its workload is topped up to seven processes per side.
- **Gate, two profiles:** a cell **blocks** only when it is over in both the release and the
  `perf` profile. A cell over in one profile only is **drift**: the report lists it with the
  profile it is over in and both changes, and it does not block. The store probe follows the same
  rule.
- **Exit status:** 0 pass, 1 block, 2 a usage, build or measuring problem (a failed process,
  unequal counts, a zero counter, a cell missing in one profile), 3 drift only. With
  `--profile NAME`: 0 pass, 1 a cell over, 2 a problem. The instruction counter is
  `proc_pid_rusage` on macOS and `perf_event_open` (user-mode instructions of the measuring
  thread; `kernel.perf_event_paranoid` at most 2, and a hardware PMU) on Linux; elsewhere, and
  for a Linux base from before that counter, the script runs but reports a problem.

A campaign with cached bases takes two candidate builds and a few minutes of measuring; the
timings are in `performance.md` § "Short campaign protocol". The builds' wall time on an
18-CPU Apple workstation that other builds shared (load 10–13), slots cold, default QoS: one
commit in both profiles 271 s side by side (release 210 s, `perf` 271 s) against 455 s one
after the other at `--jobs 4`; all four builds of a pair 381 s side by side (release about
310 s, `perf` about 380 s, the `perf` build of `x86jit-core` with its one codegen unit the
longest), where one after the other they take an estimated 15 min at default QoS and up to an hour
under `taskpolicy -c background`.

### Performance campaign in CI

`.github/workflows/perf-gate.yml` runs the campaign on GitHub-hosted aarch64 Linux runners
(`ubuntu-24.04-arm`), with an independent advisory x86-64 Linux leg (`ubuntu-24.04`). The
arm64 leg determines the performance gate and the workflow result, using a hardware PMU
through `perf_event_open`. Hosted x86-64 runners lack that counter; the advisory leg uses
Valgrind Cachegrind's software instruction count (`Ir`). It starts by hand or on a push to
a `ci/perf-*` branch; it is not part of
`ci.yml` and does not gate `main` by itself.

```sh
gh workflow run perf-gate.yml -f base=<sha> -f candidate=<sha>   # any two commits or refs
gh workflow run perf-gate.yml -f candidate=<sha>                 # base: merge base with origin/main
gh run list --workflow perf-gate.yml                             # find the run
gh run watch <run-id>; gh run download <run-id>                  # follow it; fetch the artifacts
git push origin HEAD:ci/perf-<name>                              # pushed commit vs its merge base
```

- **Inputs.** `base` and `candidate` take a commit (full or short SHA) or a ref (`main`,
  `origin/main`, a branch name); a commit on no branch is fetched by SHA. An empty `candidate`
  is the commit of the ref the run starts on (`--ref`, default `main`); an empty `base` is the
  candidate's merge base with `origin/main`. Dispatch from `main` (the default): its scripts
  and toolchain then build and measure, and the caches it saves serve every ref.
- **Jobs.** `sides` resolves the two commits and checks the counter on a runner of the
  measuring kind (`kernel.perf_event_paranoid` from the image's 4 to 2 with `sudo sysctl`,
  then `perf_campaign.py counter-check`), so a runner without a counting PMU stops the run
  before any build. Then four `build` jobs at once, a matrix of side × profile, each on its
  own runner: it restores its side's binaries from the cache, or else installs pinned Nix,
  restores the Nix store and enters the `no-freebsd` dev shell as `ci.yml`'s aarch64 job
  does, fetches its commit and runs `perf-campaign.sh --build-only --profile <profile>
  <commit> <commit>` with every CPU of the runner; it uploads the binaries as the artifact
  `perf-bin-<side>-<profile>` (7 days). A candidate equal to the base builds nothing. Last,
  `measure`, on its own runner: the counter check again, the Nix store and the dev shell
  (the binaries are linked against its glibc in the Nix store), the four artifacts, and
  `perf-campaign.sh --prebuilt` with `--parallel` = the runner's CPUs, otherwise the
  defaults. No build runs on the measuring runner.
- **Advisory x86-64 job.** `advisory-x86-64` needs only `sides` and uses those exact resolved
  base and candidate commits. It reuses `ci.yml`'s `ubuntu-24.04`, pinned Nix installation,
  `default` dev shell and `nix-v1-Linux-x86_64-default-<flake hash>` store cache. The pinned
  shell has no Valgrind, so the job installs it with `apt-get install valgrind`, logs its
  version and fetches both commits. It runs `perf-campaign.sh --counter cachegrind
  --advisory-label x86-64`, building all binaries before measuring. Both profiles and the
  +0.5% rule match arm64. `--parallel` is the CPU count; timeout is 120 minutes including builds.
- **Software counter region.** The harness uses the optional bench-only `cachegrind`
  feature, `VALGRIND_INCLUDE=/usr/include` and a C shim including the installed
  `valgrind/cachegrind.h` (no new Rust dependencies). Without `VALGRIND_INCLUDE`, ordinary
  `--all-features` checks use no-op hooks and require no Valgrind installation.
  `--instr-at-start=no --cache-sim=no --branch-sim=no` leaves instrumentation
  off during setup, cache warming and JIT compilation. START/STOP client requests bracket
  the warmed `steps`/`execute` call at the existing counter boundaries; Machine32 waits for
  compile workers before measurement. Each process runs one cell and one measured round;
  its Cachegrind `summary:` Ir is divided by the harness's validated guest-step count.
  `--smc-check=all-non-file` covers generated JIT code. Missing, malformed or zero Ir and
  missing/multiple output rows are infrastructure problems. See the
  [Valgrind manual §5.3, §5.7 and §5.9.2](https://valgrind.org/docs/manual/cg-manual.html).
  The campaign overlays this checkout's identical instrumented harness on both revisions,
  retaining each revision's core/backend. Its local binary cache includes the backend and
  harness hash. Prebuilt inputs must already contain the instrumented binaries.
- **Software cells and runtime.** One sample per side, no side interleaving, repetitions
  or bimodal top-up. Base cells finish before candidate cells start. The software backend
  measures the full arm64 gate set and retains its six supplemental JIT/device cells:

  | Harness | Workloads | Paths | Size |
  |---|---|---|---|
  | `real16_loops` | all 16 arm64 workloads | all nine arm64 paths | arm64 divisors: default 8, straight-line 1 |
  | `interpreter_store_probe` | widths 8/32, single/crossing, recovery off/on | all eight arm64 store cells | 200,000 iterations × 16 stores |
  | `machine32_loops` | register, memory | application-interp32, application-jit32 | 100,000 iterations |
  | `machine_exits` | store8 | handler, flat32 and paged32 | 10,000 iterations |

  There are 144 Real16 cells, eight store cells, and six supplemental cells per profile:
  two profiles × two sides × 158 cells = 632 Valgrind processes, with `--parallel "$(nproc)"`.
  The store probe brackets its warmed run with the same START/STOP requests and bypasses
  the PMU; Ir is normalized per store and feeds the existing two-profile store gate.
  Selected/dropped lists are logged and saved in reports and analysis JSON. No cells are
  currently excluded as unsupported. Any future unsupported cell must be listed with its
  reason; unexpected execution/counting failures remain infrastructure problems. Explicit
  `--no-store` omissions are also listed with that reason.
  Hosted trials of the earlier twelve-cell suite measured each profile in about five
  seconds; the full set is expected to take a few minutes. Builds dominate wall time:
  the four builds took about 650 seconds each in those trials. The full-suite measuring
  estimate awaits a Linux dispatch.
- **Randomization** is off as on any Linux host: `setarch <machine> -R`, which needs no
  privilege.
- **Caches.** Each build job caches its binaries with `actions/cache`, key
  `perf-bin-v2-Linux-aarch64-<commit>-<profile>-<toolchain>-<Cargo.lock hash>`, the toolchain
  being the hash of the checkout's `flake.nix` and `flake.lock`, which pin it, so a cached side
  needs no Nix. Every run saves what it built (an entry is a few tens of MB), but GitHub
  scopes an entry to the ref that saved it: an entry saved by a run on `main` (a dispatch from
  `main`, the default) serves every ref, so several candidates against one `main` commit
  build that base once, while an entry saved by a push to a `ci/perf-*` branch serves only
  that branch's later runs. The Nix store entry is `ci.yml`'s aarch64 one,
  `nix-v1-Linux-aarch64-no-freebsd-<flake hash>`, saved from `main` only.
- **Concurrency.** One run per pair: a push to a `ci/perf-*` branch cancels that branch's
  older run; dispatches of different (base, candidate) inputs run side by side, and a repeat of
  the same pair waits.
- **Result.** The `measure` job summary holds the combined verdict, the blocking and drift
  cells with each profile's change, the problems, the path means and each profile's
  `report.txt`. The artifact `perf-gate-<base>-<candidate>` (30 days) holds the `--out`
  directory (`raw/`, `report.txt`, `analysis.json`, `cells.csv` per profile; `combined.txt`,
  `combined.json`, `campaign.log`) and each binary's `meta.txt` and build log. The run fails
  on BLOCK (exit 1) and on a problem (exit 2); DRIFT (exit 3) passes with a warning
  annotation; PASS adds a notice.
- **Advisory result.** The x86-64 logs and job summary show
  `x86-64 ADVISORY VERDICT: PASS`, `DRIFT` or `BLOCK`, with the over-limit cells and each
  profile's change. Only arm64 prints `COMBINED VERDICT`; x86-64 results never enter that
  combination. Reports name `software counter: cachegrind Ir`; Ir comparisons are within
  that backend, not against arm64 hardware counts. `--advisory-label` makes BLOCK and DRIFT exit 0 while preserving the verdict
  in reports and JSON; usage, build and measuring problems still fail. The advisory job
  uses `continue-on-error: true` to leave the workflow result determined by arm64, including
  when infrastructure fails: failed steps remain visible, and an error annotation, logs and
  job summary explicitly mark `x86-64 ADVISORY VERDICT: PROBLEM`. The separate artifact
  `perf-gate-x86-64-advisory-<base>-<candidate>` keeps available raw data, reports, campaign
  and build logs for 30 days, including each process's `.cg`, `.stdout`, `.log` and normalized `.csv`.
- **Duration**, measured on a smoke run (base = candidate, every cell +0.000 %, PASS): with
  nothing cached about 14 min — two build jobs at once, each 1–2 min of Nix setup then the
  build (release about 5.5 min, `perf` about 7.5 min, on every CPU of the runner), then `measure`
  about 4 min (Nix setup about 1 min, measuring both profiles under 3 min). With both sides
  cached about 5 min: the build jobs take seconds each, and `measure` is the rest. A cached
  base and a new candidate take the cold time, since the candidate's builds are the longest
  path either way. The timeouts are 120 min per build job and 60 min for `measure`.

### Host profilers (perf, samply)

A host profiler sees compiled guest code as unnamed addresses until the embedder names it.
Two writers do; neither opens a file, and neither costs anything when it is not installed:

- `jitdump::Jitdump` with `JitBackend::set_code_lifecycle_observer` (preferred): timestamped, so
  a reused code address keeps its units apart, and it never pins code. The module's example
  (`x86jit-cranelift/src/jitdump.rs`) opens `jit-<pid>.dump`, makes the executable mapping
  `perf` finds it by, and installs the writer. Install it before the first compile.
- `perfmap::PerfMap` with `set_compiled_code_observer`, or `X86JIT_PERF_MAP=1` under
  `enable_environment_diagnostics`: `/tmp/perf-<pid>.map`, which `perf report` reads as it is.
  It keeps every compiled unit for the backend's lifetime.

```sh
# Linux, perf: jitdump timestamps are CLOCK_MONOTONIC, so sample with the same clock.
perf record -k CLOCK_MONOTONIC -g -o perf.data ./embedder
perf inject --jit -i perf.data -o perf.jit.data     # writes jitted-<pid>-<index>.so beside the dump
perf report -i perf.jit.data
# Linux and macOS, samply: finds jit-<pid>.dump when the program opens it.
samply record ./embedder
```

A Machine unit is named `<regime> r<cpl>[ pg] 0x<linear>` (`pm32 r3 pg 0x00412f40`; regimes
`real`, `bigreal`, `v86`, `pm16`, `pm32`), an Application block `jit_0x<rip>` and a region
`jit_region_0x<rip>`. Parse only the regime prefix; code that needs the fields reads
`CompiledCode::guest` (decision-35 §8). Code bytes are zeros of the right length, so `perf
annotate` shows nothing useful unless the dump is built with `Jitdump::with_code_bytes`.

### Build profiles for tests

Tests build in the dev profile. The workspace is at `opt-level 0`, and the run-time dependencies
(the decoder, Cranelift and the JIT module, and the test-data readers) are at `opt-level 3`, as
listed in the root Cargo.toml. Debug assertions and overflow checks stay on. An edit to a
workspace crate rebuilds no dependency.
### Test layout

x86jit-tests builds a few test binaries instead of one per file:
- the area groups (`legacy`, `differential`, `codegen`, `exits`, `memory`, `threads`, `isa`) are
  `tests/<group>/main.rs`, with one module per test file;
- a file that defines a `#[global_allocator]`, and `fuzz_robustness`, stay single-file binaries.

To add a test file to a group, put it in `tests/<group>/` and add its `mod` line to that group's
`main.rs`. Cargo does not find it on its own. A test's nextest name is
`x86jit-tests::<group> <file>::<test>`. A new test that takes over about 6 s locally goes to the
slow list before the push (§ Test tiers).
## Test tiers

The test suite runs in three tiers, each a nextest profile in `.config/nextest.toml`.
The overrides of the default profile (the code-memory group) apply to all three.

| Tier | Profile | Contents | Runs where |
| ---- | ------- | -------- | ---------- |
| fast | `fast` | every test except `fuzz_robustness` and the slow list | locally: the worker before hand-back and the supervisor before a push (`scripts/test-scope.sh`, the Definition of Done) |
| full | `ci` | every test except `fuzz_robustness`, with a JUnit report; plus the release subset and the optimized legacy binary | CI, on every push that runs the gate, both Linux lanes, in three shards each, before `main` |
| heavy | `heavy` | `fuzz_robustness` and the ignored soaks (`dense_reclamation_soak`, the 100,000-unit bound) | off the path to `main`: by hand today, a scheduled workflow later |

```sh
bash scripts/ci-gate.sh fast      # the fast tier: cargo nextest run --profile fast ...
bash scripts/ci-gate.sh tests     # the full tier in one piece
bash scripts/ci-gate.sh tests 1-of-3   # one of CI's shards: --partition hash:1/3
bash scripts/ci-gate.sh heavy     # the heavy tier: --profile heavy --run-ignored all
cargo nextest run --profile fast -p x86jit-tests --test codegen   # the profile takes any selection
```

The **slow list** is `.config/slow-tests.txt`: one test per line, `<binary-id> <test-name>`,
with `only=<lane glob>` for a test that exists only on some lanes (`linux-x86_64`,
`linux-aarch64`, `macos-aarch64`). A test enters it when it takes longer than 5 s on any
lane. The fast profile's filter is generated from it; after editing the list, run
`python3 -B scripts/test-tiers.py sync`, and the gate-script tests fail while the two
differ.

**Before a push, a worker puts every new test that takes over about 6 s locally into the
slow list.** The CI runners are slower than most workstations, so such a test is likely to
pass 10 s there. The command reads a run's JUnit report, or its captured terminal output,
and prints the lines to append (exit status 1 when there are any):

```sh
python3 -B scripts/test-tiers.py missing target/nextest/fast/junit.xml   # also with CARGO_TARGET_DIR set
cargo nextest run ... 2>&1 | tee out.txt; python3 -B scripts/test-tiers.py missing out.txt
python3 -B scripts/test-tiers.py missing target/nextest/fast/junit.xml >> .config/slow-tests.txt
python3 -B scripts/test-tiers.py sync      # after editing the list
```

The **ratchet** keeps the fast tier honest in both directions. The CI job *fast-tier
ratchet* (`scripts/test-tiers.py report`) reads the timings of all six shards and looks for
tests that the fast tier runs and that took more than 10 s on either lane, and for listed
tests that apply to a lane and that it did not report. It runs no test, and neither the test
jobs nor *gate* depend on it, so a slow test costs no rerun:

- on every ref but `main` a finding is a **warning**: an annotation and the job summary hold
  the lines to append (also in the `slow-tests-missing` artifact), with `only=` filled in
  when the other lane does not have the test;
- on `main` a finding **fails the job**, and so the run. A push to `main` that skips the
  tests checks the timings of the run that tested the commit, so a warning left on a branch
  turns red on `main` a minute after it lands and on each later landing, until the lines are
  in the list. A docs-only push has no timings and is not checked.

Append the lines, run `sync`, and land them with the next change; that push needs no other
fix. Findings are also the output of an individual run:
`python3 -B scripts/test-tiers.py ratchet --tier fast <junit.xml>` checks one at the CI bound
and prints the tests between 5 s and 10 s as candidates; the gap absorbs the run-to-run
variance of shared runners. Each shard's report is kept for 30 days as the artifact
`junit-<lane>-<k>-of-3`.

Every test of the full tier still runs before `main`, in CI on Linux x86-64 and aarch64; the
slow list does not run on the developer's machine for every change. Darwin-specific slow
tests are covered only by a local full run (`bash scripts/ci-gate.sh tests`) until a macOS
lane exists.

## Test scope

`scripts/test-scope.sh` chooses the smallest local command set that covers a branch's
changes. It is meant for workers' inner loops and for the local gate before work is handed
back; both scopes that run tests use the fast tier (§ Test tiers). It does not replace CI:
GitHub runs the full gate, slow tests included, on every push except a docs-only one
(§ Git remote and CI), which `--scope` identifies there.

```sh
bash scripts/test-scope.sh origin/main            # classify the changes, print the commands
bash scripts/test-scope.sh --run origin/main      # run them; keeps going, exits 1 on any failure
bash scripts/test-scope.sh --scope origin/main    # print only the scope (`none` for an empty diff)
bash scripts/test-scope.sh --classify <path>...   # the class of each path
bash scripts/test-scope.sh --plan legacy-only     # one scope's commands, without a diff
```

The changed paths are those that differ between the working tree and the merge base with
the base ref (the commits of `git diff <base>...HEAD` plus staged and unstaged edits),
together with untracked files. A rename counts at its old path and at its new one. Each
path is docs, legacy or shared, and the widest class present selects exactly one scope:

| Scope | Selected when | Runs |
| ----- | ------------- | ---- |
| docs-only | every path is docs: under `backlog/` (except `backlog/docs/compat/`), a `*.md` or `*.txt` outside the crate, `scripts`, `vendor` and dot-config directories, or the `oracles` submodule. An empty diff runs nothing. | `cargo fmt --check`, the guest-agnostic guard and pre-commit on the changed files; no build |
| legacy-only | every path is legacy or docs | fmt, the guard, clippy with `-D warnings`, `test_legacy_scope.py`, in the fast profile every test binary that selects Real16 or a CPU model (all `legacy_*` and `real16_*`, `ss286`, `cf16`, `compat` and others), the shared checks `boundary`, `environment_boundary`, `run_steps`, `irq_shadow`, `retired_count`, `smc`, `cross_region_*` and `application_codegen`, the `x86jit-core`, `x86jit-cranelift` and `x86jit-tests` unit tests, and `cargo check --workspace --tests` for both Linux targets |
| shared | any other path | the fast tier: every `scripts/ci-gate.sh` step that CI runs on either lane, except that `fast` replaces the full tier (`tests`, `ratchet`, `release`, `legacy-*`); both Linux cross-checks, the FreeBSD checks unless `XJ_DEVSHELL=no-freebsd`, and the gate-script tests |

The legacy paths are `interp/legacy.rs`, `interp/i8086.rs`, `lift/legacy.rs`,
`lift/i8086.rs`, `vm/nec.rs`, `vm/i8086.rs` and `model.rs` under `x86jit-core/src/`, with
their submodules; `ir/verify/legacy_probes.rs`; `x86jit-tests/tests/legacy_*`; the two
support files that only legacy tests include; and `backlog/docs/compat/`, the ISA map that
the `compat` test checks. `x86jit-core/src/legacy.rs` and `vm/legacy.rs` are shared: every
vCPU uses the types the first defines, and the second holds `run_dispatch`, which is also
the Long64 and Compat32 dispatch loop. The call-graph evidence is in the script.

`scripts/tests/test_legacy_scope.py` keeps the legacy-only scope sound, and CI runs it in
the gate-script step. It fails when shared engine code gains a reference into a legacy
module, when `alias_context` (the one legacy function that application dispatch calls)
changes, when a legacy file implements a shared type or contains a doctest, and when a test
that selects Real16 or a CPU model is missing from the legacy-only set. If a new reference
is reached only from Real16 or a Machine profile, record it with its reason in the test's
`REVIEWED_ENTRY_POINTS`; otherwise remove that module from `legacy_paths` in the script.
`scripts/tests/test_test_scope.py` checks the classifier itself on throwaway repositories.

```sh
python3 -B -m unittest discover -s scripts/tests -p test_legacy_scope.py -v
python3 -B -m unittest discover -s scripts/tests -p test_test_scope.py -v
```

## Git remote and CI

`origin` is the public GitHub repository, <https://github.com/unemu-org/x86jit>
([decision-26](../decisions/decision-26%20-%20GitHub-as-the-primary-forge.md)).
Push only there, at the maintainer's request; a push is public at once. A Forgejo
copy pulls a read-only mirror of it as a backup and receives no pushes. CI runs
only on GitHub Actions, and the workflow publishes nothing.

- **GitHub**: `.github/workflows/ci.yml` runs on every push, on pull requests and
  on manual dispatch; pull requests are disabled on the repository, so in practice
  pushes and dispatches start it. It has five jobs.
  - **plan** (`ubuntu-24.04`, about a minute) checks out the full history and runs
    `scripts/ci-plan.py`, then the gate-script tests
    (`python3 -B -m unittest discover -s scripts/tests -p 'test_*.py'`). The plan
    decides:
    - a **push to `main` whose commit already has a run, on any branch, in which every
      test job and *gate* succeeded** (a `push` or `workflow_dispatch` run of `ci.yml`, found
      through the Actions API by commit SHA) skips the test jobs. This is the normal
      case after a `ci/*` branch passed and `main` is fast-forwarded to it;
    - otherwise the changed paths are classified with `scripts/test-scope.sh --scope`
      against the previous tip for a push to `main`, the merge base with `origin/main`
      for any other push, and the base commit of a pull request. **Docs-only**
      (§ Test scope: nothing under the crates, `scripts`, `vendor`, `.github`,
      `.cargo`, `.config`, no Cargo or flake file, no test fixture) runs fmt and the
      guest-agnostic guard in the plan job, without Nix — fmt through the runner's
      rustup at the Rust version `flake.nix` pins (`XJ_DEVSHELL=host`) — and stops;
    - **legacy-only and shared** run the full gate.

    Every doubt runs the full gate: a failed API lookup, an event other than push or
    pull request, a missing base commit, an empty diff, a classifier error, or the
    plan script itself failing.
  - **test (x86_64, …)** on `ubuntu-24.04` and **test (aarch64, …)** on
    `ubuntu-24.04-arm`, when the plan asks for the gate: six parallel parts per
    architecture. Every part installs pinned Nix, restores the Nix store and the Rust
    dependency cache, and uses the devShell from `flake.lock`.
    - **1-of-3, 2-of-3, 3-of-3** are the shards of the workspace nextest run with Unicorn
      and without `fuzz_robustness` (the full tier, nextest profile `ci`,
      `--partition hash:K/3`: a test's shard depends only on its name). Each uploads its
      JUnit report for the ratchet. There is no separate Compat32 lane: its 22 tests
      (`differential32` and the two `*_matches_interp_32` fuzz tests) run in the shards.
    - **checks** runs fmt, the guest-agnostic guard, clippy with all features and
      `-D warnings`, cargo-deny, the release subset, workspace doctests with all
      features, and a workspace/test type-check for the opposite Linux architecture; the
      x86-64 one adds separate FreeBSD compile-check steps for both architectures. The
      release subset builds only the binaries it runs (§ Test tiers).
    - **legacy-release** runs the whole `legacy` test binary of `x86jit-tests` in the release
      profile. **legacy-forced** (aarch64) and **legacy-scripted** (x86-64) run it once more
      with `X86JIT_TEST_MACHINE_JIT` set, without the modules `machine_*`, which choose their
      modes themselves; `environment_compiles_machine_entries` fails a lane whose mode enters
      no compiled unit. Each part is bounded to 20 minutes, build included.

    The cross-check uses default features because the cross architecture's
    Unicorn library is unavailable; each native lane tests Unicorn. The x86-64 Linux
    shards also exercise the cfg-gated native oracle.
    After the devShell succeeds, later gates run even if an earlier gate fails; the
    test jobs also run when only the gate-script tests failed. Any part's failure fails
    the workflow, without cancelling the others, and *Re-run failed jobs* repeats only
    that part.

    Each shard builds its own test binaries. Building once and handing the shards a
    `cargo nextest archive` (574 MB for the dev profile) would end about 2.5 min later:
    the shards need the Nix store for the binaries' libraries, so they repeat the setup
    (about 2 min), while the build they would save takes 2 to 2.5 min. Three shards,
    because the longest tests take 3 min and the `checks` part about 9; more shards
    would not shorten the run by much and the organization's limit is 20 concurrent jobs
    (the free plan's, for public repositories as well). A run uses twelve at once.
  - **gate** is the one check that stands for the run: it passes when plan passed and
    every test part did, or when the plan skipped them (docs-only, or a commit that
    already passed). It always runs, so it is the job to name in a branch protection
    rule; the parts' names change with the shard count.
  - **fast-tier ratchet** checks the slow list against the shards' timings (§ Test tiers);
    it warns, and on `main` fails, outside the gate.
  - **warm caches** (both architectures), on every push to `main`, so the caches other
    refs restore stay present. It is the only job that saves caches: a test part builds
    only a part of what the dependency cache holds. It restores the Nix store and
    the Rust dependency cache; on a dependency-cache miss (a changed `Cargo.lock`,
    toolchain or evicted entry) it builds what the test jobs build without running
    any test (`ci-gate.sh clippy`, `build-tests`, `build-release` and the cross
    checks), and saves both.

  GitHub supplies the job checks; this workflow posts no commit statuses of its own.
  Combined gate logs are retained as `ci-logs-<arch>-<part>` (and
  `ci-logs-plan` for the docs-only lane) artifacts for seven days. Installer and cache
  diagnostics remain in the Actions job log.
  All actions are pinned to commit SHAs, checkout does not persist credentials, and
  the repository permissions are `contents: read` and `actions: read` (the plan's run
  lookup and the ratchet's artifact download, with the default token). No configured secrets are needed, and every runner
  is GitHub-hosted.
  Caches: the Nix store (`nix-community/cache-nix-action`, keyed by OS, architecture,
  dev shell and the flake files), the Rust dependency cache (`Swatinem/rust-cache`)
  and the pinned 80286 corpus, shared between architectures. The Rust dependency cache
  holds the Cargo registry and git checkouts and the compiled dependencies under
  `target/` of every profile and target the gate builds (dev, test, the release subset,
  cross checks); workspace crates are pruned, so the project's own crates always build
  fresh. It has one entry per architecture and dev shell (`shared-key`), keyed further
  by the toolchain's `rustc -vV`, the Cargo manifests and lockfile and the `CARGO*` /
  `RUST*` variables, and the test and warm-caches jobs share it. The former cache of the
  whole `target/` (7.7–8.3 GB per architecture) is gone: restoring it took longer than
  the dependency builds it saved. The steady state is two Nix stores, two dependency
  entries and the corpus, which must stay under GitHub's 10 GB per repository; check
  with `gh api repos/unemu-org/x86jit/actions/cache/usage` and `gh cache list`.
  Only pushes to `main` save caches (the warm-caches job); every other ref restores `main`'s,
  as GitHub scopes caches, and per-branch copies would evict them. A corpus cache miss
  fetches the corpus, and `SS286_REQUIRED=1` makes an absent corpus fail the test gate.
  The `oracles` submodule is deliberately not checked out: these gates use in-code
  witness values, while `vendor/80286/fetch.sh` fetches its pinned corpus separately.
  Manuals remain necessary when deriving new hardware facts.
  Before the shards (2026-11) a run took 25 to 36 minutes, of which the Unicorn test step
  was 18 to 28; with them and warm caches the expected time is 11 to 13 minutes, for about
  80 instead of 52 runner-minutes; the four optimized legacy jobs (2026-12) add about 30
  runner-minutes in parallel. A docs-only push finishes in under 3 minutes.
  Each test job has a 90-minute timeout.
  Every push to `origin` starts a run. To rerun a ref without a new push, dispatch it
  with an authenticated GitHub CLI, `gh workflow run ci.yml --ref <ref>`; read the
  result in the commit's checks or with `gh run list --workflow ci.yml`. A dispatch
  always runs the full gate.
  A newer run on the same ref cancels an older one (concurrency group
  `ci-<workflow>-<ref>`), except on `main`: a `main` run classifies only the paths
  since the previous push, so each one finishes.
- **Perf gate**: `.github/workflows/perf-gate.yml` runs the decision-23 performance campaign
  on hosted aarch64 Linux runners with an advisory x86-64 Linux leg, on dispatch or a push
  to a `ci/perf-*` branch (§ Performance campaign in CI).
- **Local macOS**: `cargo nextest`, clippy and fmt additionally cover
  aarch64-apple-darwin. The Linux hosted lanes do not replace checks of Darwin-specific
  code. The native x86-64 Linux oracle and the real-program ladder do not run on macOS.
- The pre-push hook `ladder-smoke` builds `../unemulinux`, which does not compile on macOS. On that
  host the hook cannot pass; skipping it (`SKIP=ladder-smoke git push`, never `--no-verify`) is the
  maintainer's call for each push, after the other pre-push hooks have passed.

Run an individual CI gate from the repository root (the script enters the Nix
devShell for Cargo commands and writes `ci-logs/<step>.log`, or
`ci-logs/cross-<target>.log` for cross-checks):

```sh
bash scripts/ci-gate.sh fmt
bash scripts/ci-gate.sh clippy
bash scripts/ci-gate.sh deny
bash scripts/ci-gate.sh corpus       # fetch the corpus before the full test gate
bash scripts/ci-gate.sh tests         # all of it; CI runs tests 1-of-3, 2-of-3, 3-of-3
bash scripts/ci-gate.sh ratchet      # checks that run's report
bash scripts/ci-gate.sh release
bash scripts/ci-gate.sh legacy-release   # also legacy-forced, legacy-scripted
bash scripts/ci-gate.sh doctests
bash scripts/ci-gate.sh cross aarch64-unknown-linux-gnu   # on x86-64
bash scripts/ci-gate.sh cross x86_64-unknown-linux-gnu    # on aarch64
bash scripts/ci-gate.sh cross aarch64-unknown-freebsd
bash scripts/ci-gate.sh cross x86_64-unknown-freebsd
python3 -B -m unittest discover -s scripts/tests -p test_ci_gate.py -v  # gates, plan, workflow
XJ_DEVSHELL=host bash scripts/ci-gate.sh fmt   # fmt without Nix, as the docs-only lane runs it
python3 -B -m unittest discover -s scripts/tests -p test_legacy_scope.py -v   # § Test scope
nix shell nixpkgs#actionlint -c actionlint .github/workflows/ci.yml
```

`CI_LOG_DIR` overrides the log directory; the script preserves the failing command's
exit status through `tee`. The script tests stub external commands, checking dispatch,
required corpus settings, all four cross-targets and failure propagation without running
the full gate. `test_ci_gate.py` also runs `scripts/ci-plan.py` against throwaway
repositories and a stubbed `gh`, and checks the workflow's plan, docs-only, shard, gate,
ratchet, cache and skip steps.

The FreeBSD lane runs `cargo check --locked --workspace --tests --target <target>`
with default features. It type-checks the libraries and test code, including the
FreeBSD code-memory and fork branches, without linking or executing FreeBSD binaries.
Unicorn is disabled because its target library is unavailable. Runtime coverage
remains with embedders until a FreeBSD runner exists.

`flake.nix` explicitly selects stable Rust **1.98.1**, with both FreeBSD targets in
the rust-overlay `targets` list. `flake.lock` pins the overlay to
`89750a2ef1c6a44db9f4251b16c23deffdcfddff`; its release manifest supplies prebuilt
`rust-std` archives dated **2026-09-03** for both targets. No nightly, `-Zbuild-std`,
FreeBSD sysroot or cross-linker is needed. The previous overlay pin selected 1.96.1,
whose manifest omitted ARM64 FreeBSD std. The selected release distributes both targets
([Rust target documentation](https://doc.rust-lang.org/rustc/platform-support/freebsd.html)).
This toolchain update leaves the workspace's declared Rust 1.95 MSRV unchanged.
Successful direct Cargo checks were reproduced with rustup stable 1.98.1 and both
prebuilt target libraries installed, outside the Nix devShell's 1.96.1 compiler.

On a cold machine, `nix develop --no-update-lock-file` fetches the pinned toolchain
and target components through Nix. In an offline environment, provision these first;
the FreeBSD archives are
`https://static.rust-lang.org/dist/2026-09-03/rust-std-1.98.1-aarch64-unknown-freebsd.tar.xz`
and
`https://static.rust-lang.org/dist/2026-09-03/rust-std-1.98.1-x86_64-unknown-freebsd.tar.xz`
(hashes are in the pinned overlay manifest). An installed rustup target does not
provide std to the Nix compiler; always use the gate to select the pinned toolchain.
