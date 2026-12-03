---
id: decision-36
title: 'Bulk string port I/O for in-process devices'
date: '2026-12-03'
status: accepted
---

Proposed 2026-12-03 for bead xj-eio.1, at 78d381f7. Accepted by the maintainer 2026-12-03: option A (DeviceIo::string_transfer, default NotSupported); Q2 yes (legacy L::String path first, shared real-mode walk second); Q3 yes (code-tagged and watched pages stay one element at a time in the first landing). It
extends decision-28 (in-process device access) and keeps decision-16's step contract. It
changes no accepted text. No code changes with this record. Every cost is ASSUMED unless it
says MEASURED.

# Bulk string port I/O for in-process devices

## Context

### The measurement

An embedder ran an installer that copies many small files. Its copy phase made **14.8 M
single-word device calls** for `REP INSW` from a disk controller's 16-bit data port in 10.7
virtual seconds: 256 calls per 512-byte sector, **95.7 %** of all port transfers (the port
census, `vm/port_census.rs`, xj-eio.4). All of them ran interpreted and were served one word
at a time. MEASURED by the embedder with the census; the host time those 14.8 M turns cost
is UNKNOWN, because the census counts transfers, not time. The embedder's disk model can hand
over a whole sector in one call, so the seam it offers is a block transfer.

### How REP INS/OUTS run today

| Piece | Where | What it does |
|---|---|---|
| Lift | `IrOp::PortString` (`ir.rs`), `L::String { kind: Ins \| Outs }` (`legacy.rs`) | One element per execution; "ends the block at every port handoff" |
| Shared real-mode walk | `interp/mod.rs` `IrOp::PortString` arm | Count, index, real-mode 64 KiB limit check, then one `Exit::PortIo` per element. OUTS reads its source and advances RSI/RCX at once; INS leaves `pending_port_in` and `port_string_in` (`state.rs` `PortStringIn`) with the next index and count |
| Legacy walk | `interp/legacy.rs` `L::String` (Ins/Outs branch) | The same, after `segment_access` and, for paged INS, `paging::probe` of the destination |
| I/O permission | `PrivilegeCheck::RepIoPort` (`interp/legacy/privilege.rs`) | CPL/IOPL, V86 and the TSS bitmap, re-run each element because each element re-enters the instruction |
| Completion of INS | `finish_port_input` (`interp/legacy.rs`), `finish_port_string_in` (`interp/control.rs`) | Store the captured answer, then advance RDI/RCX and RIP; a store fault keeps the answer for the retry |
| Device service | `vm/device.rs` `Run::access` | One `DeviceIo::access` per issued element handoff, then a new dispatcher turn at the same RIP for the next element |
| Compiled code | `machine_jit::string_op` excludes Ins/Outs; `admit::walk_refusal` gives `REFUSE_WALK_PORT` | String port I/O is never compiled; the compiled block defers to the interpreter |

So each element costs one dispatcher turn, one block resolve, one privilege check, one
request build, one handler call and one completion.

### Contracts this must keep

- **Steps (decision-16 §2, decision-28).** One step per completed REP iteration; the port
  handoff owns its element's step even while IN's value is pending; the whole instruction
  retires once, at its last element; an empty REP counts one. `DevicePosition` gives the
  handler `steps` and `retired_instructions` at its transfer.
- **Restart (SDM Vol 3A §7.6; Vol 2B §4.3 REP, p. 4-564).** A REP can be suspended by an
  exception or interrupt between iterations; RIP names the string instruction, the index
  registers name the next element, and the count holds its value after the last successful
  iteration.
- **INS may read without writing (SDM Vol 2A §3.3 INS, pp. 3-464–465; Vol 2B §4.3 REP,
  p. 4-564).** If the store faults (for example #PF), the port read has already happened.
  The engine keeps that answer (`PortStringIn::value`) so the retry does not read the port
  again.
- **Per-element permission (SDM Vol 2A §3.3 INS, Operation; Vol 1 §20.5.2).** The IOPL and
  bitmap test is part of every element.
- **Device rules (decision-28).** The handler is borrowed per run call; Fallback and
  DeviceFault have no device effects; `DeviceContext` effects commit only on Handled; no
  interrupt is accepted inside an unfinished unit; a deadline ends the run at an exact
  position.

## Decision

Pick one of the options below. All three keep the per-element path as the reference and the
fallback: a device that offers nothing new sees exactly today's calls.

### Rules shared by every option

These hold whichever API shape is chosen.

1. **The engine plans a chunk; the device fills it.** At the point where the dispatcher
   serves an issued string-element handoff today, the engine offers the device a *chunk*
   that starts with that element. The chunk length `n` is the smallest of:
   the count register (RCX masked to the address size; 1 without REP); the elements before
   the destination (INS) or source (OUTS) leaves the current 4 KiB page, the segment limit,
   the address-size wrap (16-bit offsets at 64 KiB; the real-mode #GP/#SS rule of SDM Vol 3B
   §23.1.4 is left to the per-element path) or the 4 GiB linear end; the remaining step
   budget; the distance to a device deadline; and 1 while `Run::single_step` holds (INTR
   asserted with IF=1, or a queued paging invalidation).
2. **Only plain RAM takes part.** The page must translate (paging on: present, writable for
   INS under the CPU's write-protect rules, user-accessible at CPL 3), after A20 masking, to `RegionKind::Ram` that is not
   code-tagged and not watched (`watch_range`). The alignment check (#AC), where the CPU model
   has one, must not fire for the first element; with a fixed element size and stride it then
   cannot fire inside the chunk. Anything else (MMIO destination, Trap region, a code page, a
   watched page, a page fault, a limit fault) ends the chunk *before* that element, and the
   ordinary per-element path runs the element and raises the fault exactly as today.
3. **Nothing past the chunk can fault.** Because rule 2 checks every element of the chunk
   before the device is called, the INS stores of a Handled chunk cannot fault. That avoids
   the SDM's "read without write" case for every element except one that runs on the
   per-element path, which already keeps its answer.
4. **The device reports exactly what it did.** It returns `k` with `1 <= k <= n`: it read
   (INS) or consumed (OUTS) exactly elements `0..k` and nothing else. Any other result means
   no element of the chunk took effect, as decision-28 already requires of Fallback and
   DeviceFault.
5. **Data is in element order.** `buf[i * size..]` is element `i`, little-endian. With DF=1
   the engine places element `i` at `offset - i * size`; the device never sees addresses.
   OUTS: the engine reads the `n` source elements from RAM before the call (RAM reads have no
   side effects, so reading elements the device then refuses is harmless).
6. **Registers and steps after a chunk.** RSI or RDI moves by `k * size` (with DF), RCX by
   `k` under REP, masked to the address size. Steps advance by `k`. The instruction retires,
   and RIP moves past it, only if element `k - 1` was the last (count reached zero, or no
   REP). Otherwise RIP stays on the instruction, which is the SDM's restart state. The
   handler sees `position` = the chunk's first element; element `i` is at `steps + i`.
7. **Interrupts and other effects land at the chunk's end.** `DeviceContext` effects (INTR,
   NMI, host stop, A20, paging invalidation, RAM writes, deadline) commit at the boundary
   after element `k - 1`. A device that would raise INTR earlier must return a smaller `k`
   (it knows where its sector ends). A deadline set during the call earlier than
   `steps + k` is a handler failure that poisons the VM, like a bad count (amended
   2026-12-03, below). A host stop request waits at most one chunk
   (at most 4096 elements).
8. **One permission test per chunk.** The IOPL/bitmap test ran for element 0. Inside the
   chunk the stores go only to non-code, non-watched RAM pages and the device cannot change
   CPU state, so the result cannot change between elements, with one exception: an INS
   store into the current TSS's I/O map. A chunk whose destination overlaps the TSS (base to
   limit, one comparison) is cut to one element.
9. **Code and data tracking.** The stores of a chunk go through the same RAM write path as
   a store of the per-element path, so dirty and source-generation notifications are the
   same. Code-tagged and watched pages never join a chunk (rule 2), so no SMC check is
   needed inside one.
10. **Compiled code is unchanged.** String port I/O stays interpreted. After this change an
    element costs about 1/n of a dispatcher turn, so compiling the turn itself would save
    little. A later bead can admit INS/OUTS to the `jit_abi::machine` string helper with the
    same chunk call if a measurement asks for it.
11. **What the embedder guarantees.** Exact `k`; no effect beyond `k` elements; bounded and
    non-reentrant (decision-28); the same device state and data as `k` single `access`
    calls would give, apart from host time; effects that need an earlier boundary shorten
    `k`.

### Option A: a defaulted method on `DeviceIo` (recommended)

```rust
#[non_exhaustive]
pub struct StringRequest {
    pub port: u16,
    pub direction: DeviceDirection, // Read = INS, Write = OUTS
    pub size: u8,                   // 1, 2 or 4
    pub elements: u32,              // n, the chunk the engine offers
    pub rep: bool,
    pub instruction_ip: u64,
    pub code_segment: u16,
    pub vcpu_id: u64,
    pub position: DevicePosition,   // element 0
    pub unit_start: DevicePosition,
}
#[non_exhaustive]
pub enum StringResult {
    /// Elements 0..k took effect, 1 <= k <= elements.
    Handled(u32),
    /// Not offered for this port: serve element 0 with `access`, as today.
    NotSupported,
    Fallback,
    DeviceFault(DeviceError),
}
pub trait DeviceIo {
    fn access(&mut self, request: &DeviceRequest, context: &mut DeviceContext<'_>) -> DeviceResult;
    /// `buf` holds `elements * size` bytes: filled by the device for INS,
    /// filled by the engine for OUTS.
    fn string_transfer(
        &mut self,
        _request: &StringRequest,
        _buf: &mut [u8],
        _context: &mut DeviceContext<'_>,
    ) -> StringResult {
        StringResult::NotSupported
    }
}
```

- **Compatibility.** A defaulted trait method is additive: existing handlers compile
  unchanged and always answer `NotSupported`, so they see exactly today's per-element calls.
- **Engine side.** The chunk planner (rules 1-3, 8) and the copy between `buf` and guest RAM
  sit at the dispatcher's string-element service, beside `Run::access`. `buf` is a 4 KiB
  stack array, so no new state. Per element the per-element path pays nothing: the planner
  runs only where a registered port's string handoff is already being served, which is cold.
- **Cost of `NotSupported`.** One extra virtual call per element for a handler that does not
  stream a port it registered. The engine can remember "this run's handler said
  NotSupported for this port" in a local of the run call, so it asks once per run.
- **Size.** About 300-380 product lines for both interpreter paths (types ~60, planner ~120,
  copy and accounting ~80, two call sites ~100). Above the line budget if both paths land
  together, so it lands as two parts: the legacy `L::String` path first (~250), the shared
  real-mode walk second (~120), each with its witness. No new cache. Which path the measured
  installer takes is read from the census before the first part.

### Option B: per-port registration of a bulk handler

`register_device_range` takes a capability, for example `DeviceRange::Ports(r)` plus
`PortCaps::STRING`, or a separate `register_string_ports(r)`; the `Table` keeps a second port
bitmap; the call is still a method like A's `string_transfer` (or a second trait object).

- **Gain over A.** The engine knows before an element runs whether a chunk is possible, so it
  never makes a `NotSupported` call, and a later compiled path could test the bitmap
  instead of calling.
- **Cost.** A registration API change and a second bitmap (one new piece of state). A
  handler can already decline per port in A, and the run-local "asked once" memory removes
  A's repeated call, so the bitmap buys little. Size about A + 60 lines.

### Option C: a new Exit variant for the embedder's run loop

`Exit::PortString { port, direction, size, elements, fragments }` returns from the run with
the chunk planned (physical fragments after translation); the embedder reads or writes guest
RAM through `Vm::read_bytes` / `write_bytes`, then calls `Vcpu::complete_port_string(k)`.

- **Gain.** Works for embedders that use the Exit path instead of `DeviceIo`.
- **Cost.** A run return per chunk (cheap next to 256 handler calls, but more than A); a new
  pending-completion state on the vCPU that snapshots, `run_steps`' `PendingPortIn` refusal
  and registration quiescence must all learn; mappings can change between exit and
  completion, so completion re-checks the chunk; the embedder writes guest RAM itself and
  must not touch other memory in between. Size about 450-550 lines: needs the maintainer's
  return threshold first (conventions.md § Optimization rows).

## Recommendation

**Option A.** It is the smallest change, purely additive, keeps the handler contract of
decision-28 (borrowed per call, effects staged in `DeviceContext`), needs no new state, and
gives the embedder the block seam it already has. B adds a registration surface for a saving
A gets with one run-local flag. C serves embedders that have not moved to `DeviceIo`, at the
price of a new pending state, and decision-28 already points embedders the other way.

## Optimization row

The landing adds a row to `backlog/docs/optimizations.md`: name "bulk port strings", owner
the chunk planner type in `vm/device.rs`, Assumes `none; a chunk ends before any page that is
not plain RAM`, Provides "one handler call and one dispatcher turn per chunk instead of per
element", Capacity "one chunk, at most one page", Off-switch a test-hooks switch that forces
`NotSupported`, Reference mode `off: bulk port strings`, Measured benefit UNKNOWN until the
landing measures the installer cell.

## Witnesses

- A scripted device that implements both `access` and `string_transfer` over the same data:
  every (address size 16/32, element 1/2/4, DF 0/1, REP or not, count 0/1/n) case, run with
  the bulk path on and off, must give equal registers, RAM, device stream, `StepRun::steps`,
  `retired_instructions` and delivery log.
- Chunk ends: page end, segment limit, 64 KiB wrap, a not-present page (#PF on exactly the
  first element past the chunk, with RDI/RCX naming it), a read-only page, an MMIO page, a
  code page, a watched page, a TSS-overlapping destination, the budget, a deadline,
  INTR asserted with IF=1.
- The device returning `k < n`, Fallback and DeviceFault (no elements take effect), a panic
  (poisoning, as decision-28).
- A run budget that ends inside a REP; `run_steps` resumed from there must continue the
  same element sequence.

## Consequences

- Positive: the measured phase goes from about 14.8 M handler calls and dispatcher turns to
  about 58 K-116 K (one or two chunks per sector). The real host saving is UNKNOWN until
  measured.
- Positive: no change for existing embedders, the Exit path, or compiled code.
- Negative: a device that raises INTR in the middle of a chunk must cut the chunk itself; a
  device that gets this wrong delays its interrupt by up to one chunk, which a guest can see.
  The witness matrix compares against the per-element path to catch it.
- Negative: two more code paths (two walks) that must stay equal to the per-element path.

## Trigger to revisit

A measurement that shows the per-chunk dispatcher turn matters (then compile it, rule 10),
an embedder that cannot use `DeviceIo` and moves heavy string I/O (then Option C), or a
device that needs element-exact interrupts inside a sector.

## Maintainer questions

- **Q1. API shape:** A, B or C? Recommended: A.
- **Q2. Landing order:** legacy `L::String` path first, shared real-mode walk second, each
  under the line budget? Recommended: yes.
- **Q3. Code-tagged and watched pages:** keep them out of chunks in the first landing (one
  element at a time there)? Recommended: yes; revisit if a loader's measured cell shows them.

## Amendment 2026-12-03: a deadline inside a served chunk (rule 7)

Accepted by the maintainer 2026-12-03 (bead xj-eio.14). Rule 7 said a deadline set during
the call earlier than `steps + k` is refused with `DeviceError`. That fault is recoverable
through `complete_device_fault`, but the device has already taken `k` elements, so a retry
loses or duplicates them, and rules 4 and 11 (with decision-28) say a fault carries no
device effects. Such a deadline is therefore a handler failure that poisons the VM, the
same as a bad count. A device sets its deadline at or after the chunk's end, which it
knows (it knows where its sector ends).

`StringRequest` also carries `last`, the position of element `elements - 1`: element `i`
is at `position.steps + i` with `position`'s retired count, except the last element, which
has `last` (one more retired instruction when it ends the instruction). Settling a chunk
uses element `k - 1`'s position, so an interrupt raised after a sector's last element sees
the position single-element service gives it.
