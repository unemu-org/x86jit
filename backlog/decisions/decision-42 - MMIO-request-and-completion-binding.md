---
id: decision-42
title: MMIO request and completion binding
date: '2026-12-05'
status: accepted
---

Proposed 2026-12-05; accepted by the maintainer 2026-12-06.

## Context

An external completion must answer the MMIO request that produced it. RIP and
CS ownership alone permits a redirected instruction, a different active vector
transfer, or a different decode mode to consume an old answer. Completed vector
and string transfers also need their identities preserved over the instruction's
own budget and host stops, without retaining device data after a code rewrite
or a remap to RAM.

## Protocol

The vCPU owns one outstanding external MMIO request. The request records a
monotonically increasing internal generation, byte address, width, direction,
and instruction identity: RIP, CS and decode mode. Application instructions
also retain an exact instruction-byte image. Machine continuations retain their
existing decoded instruction and context contract (decision-16), including
frames whose own writes alias their code. A retained REP resumes only its owned
iteration; the next iteration fetches the current code.

Only an MMIO handoff returned to the embedder creates a request, including the
MMIO handoff underlying a returned DeviceFault. Served DeviceIo transfers and
port I/O completed inside the same call do not create external requests or
record, validate or clear binding metadata.

`complete_mmio_read(value)` and `complete_mmio_write()` keep their existing
signatures and return `()`. They accept one answer for an outstanding request
of the corresponding direction and instruction owner. Unsolicited calls,
wrong-direction calls, calls after an RIP redirect, and duplicates before
consumption are no-ops. Completion never creates a new request owner.

The answer carries its request's generation. Only the matching resumed Trap
access may consume it. A changed address, transfer width, direction, mode or
instruction discards it; the actual access returns its own MMIO exit with a
fresh generation. A remap to RAM performs the RAM access instead. Retirement
or abandonment clears an unused answer. Budget and owned host stops preserve
both unanswered requests and accepted answers until their instruction resumes.

Vector and string ledger slots bind the completed transfer's address, width
and direction. Application code changes discard the ledger; transfers remapped
to RAM no longer reuse device data. Frame previews retain the existing pinned
access contract when restoring an acknowledgement within the same attempt.
Completed Machine scalar reads also keep their existing fault-evidence contract:
a later write fault retains the acknowledged read.

This is a synchronous, one-outstanding-request protocol. An internal generation
does not identify a delayed asynchronous response to an older identical exit.
Embedders must serialize exit handling and completion on each vCPU.

## State and API impact

Binding state lives in the vCPU's existing cold execution allocation, outside
`CpuState`, after the existing fields so device and operand-view offsets stay
fixed. There is no new public CPU field, CPU state size change, JIT ABI offset
change, or exhaustive-struct-literal update. Exit variants and completion
signatures are unchanged. Existing raw pending slots retain their values and
acknowledgements; they remain engine storage rather than an external completion
API.

An accepted Application completion places a transient descriptor in the existing
retry ledger for standalone replay. It carries generation and transfer identity,
including mode; stepping the same CPU under a different mode discards the answer.
Zero-budget probes preserve that descriptor. Machine completions use private run
state and leave the existing ledger unchanged, preserving sealed task/event
owners and read-only entry refusals. The ledger's internal representation is not
an embedder transfer log.

Only external retries select the checked interpreter specialization and its
memory provider. Ordinary RAM, served MMIO and port paths keep the original
provider and transfer helpers. Checked scalar and physical-transfer helpers live
separately, and literal ordinary/checked entries exclude retry-only borrows from
the ordinary dispatcher. A scoped thread-local reference makes the private
binding available during a synchronous
retry; nested execution restores the previous scope. No binding reference escapes
that execution. The public `StrMem` trait has an additive hidden default method
for selecting this specialization; existing implementers need no changes.
Transfer metadata allocates only for external multi-transfer retries and is
discarded with the instruction.

Completed handoffs continue to permit fork and device registration. A temporary
registry observation bit routes an external retry without marking an accepted
answer as an unanswered device request; retirement or abandonment removes it.

## Validation

All 26 binding witnesses pass: the three reported failure classes, normal
retirement, REP, masked vectors, code rewrites, remaps and Machine paths.
Standalone replay, pending INS stores, context edits, read-only refusals, pinned
scalar fault evidence and REP iteration ownership also pass their witnesses.

Final checks: fmt; clippy on all targets/features with warnings denied;
1,412 codegen/memory/ISA tests; 752 core library tests; 2,029 legacy tests in
release; and 178 Python script tests. Unit digests match unchanged snapshots,
without blessing.

Both sides use default features, without test-hooks, against main `34812b6c`.
The release and perf builds use the same Rust 1.98.1 toolchain. Measurements pair
and alternate base/candidate processes with build/test workers stopped, ASLR
disabled, and `machine_exits 10000 3` for Real16, Flat32 and Paged32. Three fresh
processes per mode yield nine samples per cell; the comparison uses their medians.

| Profile | Device cells within +0.2% | Worst increase | Worst cell |
| --- | --- | --- | --- |
| release | 216/216 | +0.067% | Real16, handler, out, N=10 |
| perf | 216/216 | +0.155% | Paged32, handler, rmw2, N=4 |
