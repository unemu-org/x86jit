---
id: decision-43
title: Execute-permission-fault-exit
date: '2026-12-06 12:59'
status: accepted
---
Proposed 2026-12-06; accepted by the maintainer 2026-12-06.

## Context

Instruction fetch previously treated registered `Prot` as advisory. Embedders
need optional execute enforcement for RW-to-RX code publication and invalid
function pointers, without a permission lookup on compiled execution. The
independent page callback already exists (`Vm::set_fetch_policy`, xj-ir6.17).

SDM Vol 3A §5.6.1 defines XD access rights; §5.7, Figure 5-12 distinguishes
non-present pages (P=0) from protection violations (P=1). §7.15, Interrupt 14
identifies the faulting instruction and CR2 linear address. AMD APM Vol 2
§5.6.3 independently specifies that enabled NX denies instruction fetch.
These are primary-source hardware facts. Registered byte-granular region
permissions are an embedder policy, independent of architectural NX controls.

## Decision

Reuse `Exit::UnmappedMemory { addr, access: AccessKind::Execute, metadata }`
and decision-14's owned metadata rather than add another enum variant.
`addr` is the first unavailable/non-executable byte, including an instruction
straddling a region or page. `instruction_rip()` and `saved_rip()` identify the
instruction. `page_fault_projection().is_fetch()` is true and error-code bit 0
is known: one for a mapped non-executable region or `DenyProtection`, zero for
absence or `DenyNotPresent`. Unrelated architectural bits, including I/D,
remain unknown because paging controls are not supplied by this flat-map policy.
The private-copy fetch window retains its existing Trap-fetch classification.

`Vm::set_execute_protection(&mut self, enabled: bool)` enables registered
region enforcement, off by default. Only `RX`/`RWX` allow translation. A page
callback and region enforcement compose as an intersection, checked before
copying instruction bytes. The interpreter, stepping, legacy fetches and frozen
child views use the same permission rule. Forks inherit the setting.

`Vm::protect(&mut self, guest_addr: u64, size: usize, prot: Prot)
-> Result<(), MapError>` changes an exact mapped region; a mismatch returns
`OutOfBounds`. It changes no host permissions or bytes. With fetch checks
installed it submits the range through the SMC notification/drain path (§10),
invalidating whole pages, links and pending translations before returning.
Policy changes flush translations. Embedders synchronize with running vCPUs;
already executing instructions are not recalled.

## Alternatives considered

- A new `ExecuteFault` variant duplicates the existing detailed refusal contract.
- `Exception { vector: 14 }` would imply an architectural #PF without sufficient
  paging-control knowledge and requires metadata for the address anyway.
- Per-dispatch checks add hot work and would duplicate translation invalidation.

## Consequences

Existing default-off behavior and digests remain the compatibility contract.
Reads and writes stay advisory. Consumers must read metadata to distinguish
presence and instruction RIP from the denied byte; the legacy variant name alone
is insufficient. Sub-page region boundaries are checked even on a page already
approved by the embedder callback. Revisit if a consumer requires a standalone
fault variant or the engine models complete architectural paging controls.

## Validation

On aarch64 macOS with Rust 1.98.1: fmt and all-target/all-feature clippy
(`-D warnings`) passed; the release `codegen`, `memory` and `legacy` binaries
passed all 3,127 selected tests (10 skipped). The blessed Machine unit digest
passed without blessing or fixture changes. Core/child checks passed all 770
tests (3 skipped), including the allocation-free child fetch witness. The scripts
unittest suite passed all 192 tests. New debug execute/advisory witnesses took less than
0.05 seconds each; no slow-tier additions were needed, and test-tiers sync passed.

## Performance protocol and representation

Compare `ac403f37` with this change, execute protection off, using the gate's
`real16_loops` workloads/paths and eight store-probe cells, plus the four
`machine32_loops` register/memory × Application interpreter/JIT cells. Build
both sides with Rust 1.98.1 in the ordinary `release` and single-codegen-unit
`perf` profiles (`CARGO_BUILD_JOBS=4`). Measure AArch64 macOS retired host
instructions with ASLR disabled, after builds finish. Each side/cell has
three interleaved process samples; each Real16 process uses the gate's round
count (three, seven for straight-line). Alternate base/candidate order by
sample. Machine32 uses `100000 3 <path> <workload>`, with alternating sides and
three processes per side. Compare medians, retaining the gate's bimodal checks.
The threshold is +0.2% per cell in each profile. Stores count instructions per
store; the other two families count instructions per guest step.

The policy keeps its original inline footprint and pointer-based `Option`
presence check. The callback's optional owner lives behind a thin `Arc`, balanced
by a full-word execute flag. This avoids adding tag comparisons or moving the
surrounding memory fields on the default path. `DefaultEnvironment::enter`
is explicitly inline to retain the baseline SMC helper's FP guard; otherwise
the changed call graph allowed the compiler to outline it and add calls on the
dense-code path. The FP environment behavior is unchanged.

Measured worst cell changes (all signed percentages, candidate relative to base):

| Family | release | perf |
|---|---:|---:|
| `real16_loops` | +0.156% | +0.124% |
| `machine32_loops` | +0.000% | +0.007% |
| `interpreter_store_probe` | +0.014% | +0.017% |

The full per-cell medians and gate comparisons are recorded in
[decision-43-execute-measurements.csv](decision-43-execute-measurements.csv).

312 profile/cell comparisons measured; 0 exceed +0.2%.

Binary SHA-256 witnesses (base is `ac403f37`, candidate is this working change):

| Profile | Side | Binary | SHA-256 |
|---|---|---|---|
| release | base | `real16_loops` | `563ffb5d7e8421c2bf7d77a2b55fbdc418db64afc47f587e56530e15b4a039dd` |
| release | base | `machine32_loops` | `e897879435c54d15cd4f1568f4af98bc91211d5a02015cb6984f143a2779920b` |
| release | base | `interpreter_store_probe` | `da2b5b70f09d5a0f161c095f2325d7954fe5274d9e00a2e024370169adede32d` |
| release | candidate | `real16_loops` | `1adee4c852e5d3f0d071ca87f91555c53a1b0919f6b0bf71d24dbbfecf7c864b` |
| release | candidate | `machine32_loops` | `daebf50cb7dba31331f2ccca42049ac93d77fe283b28cf7674a7461065385347` |
| release | candidate | `interpreter_store_probe` | `f69e4b09e25f7b1d09e39906584df6a3b8b68e62f3debba28053540b9d3245ad` |
| perf | base | `real16_loops` | `035c387ff98e28298be3836f92bd5f81b1de3389de2ada7e6ce2df350c568db7` |
| perf | base | `machine32_loops` | `ab6d6cbb4c666735effc57fbdc6e4f42c540c971452be688afb351fd6e531ec3` |
| perf | base | `interpreter_store_probe` | `712f8f8fb5f10f5cc2e8c13e1c221f7693f2e28742b66fae621e5ccde9b4f4fc` |
| perf | candidate | `real16_loops` | `82d95c85047a32716e3ba5e62df65e68331c63d1065d59b21fbb57a088795e6b` |
| perf | candidate | `machine32_loops` | `defdd8274967399e2012dd2ca324cdb91dd662118d5f43f561b5d2a0762faf75` |
| perf | candidate | `interpreter_store_probe` | `9d95ca0d16f475516d9a0a872d2173ffe9d26392e2c98b697c359b239100757d` |
