---
id: decision-34
title: 'Compiled Machine blocks for segmented and V86 code (J5)'
date: '2026-11-29'
status: accepted
---

Proposed 2026-11-29 for bead xj-to9.5, J5, the last stage of decision-23 §8 and of decision-27's
amendment of 2026-11-26 (§6). It builds on decision-29 (J1), decision-30 (J2), decision-31
(J2b), decision-32 (J3+J4) and decision-33 (sparse), at ca9120b1. It changes three accepted
texts, and each change is also a question below: decision-27 amendment §1's key-table row
"Segment bases and limits beyond the class: entry check (J5)" (Q1, Q2), decision-27 amendment
§6's J5 row, whose done-when was "a measured workload needs it" (Q10), and decision-32 §6's
FS/GS `Address` lowering, which J5 widens (Q3). Everything else in decisions 20, 23 and 27-33
stands. No code changes with this record. The embedder numbers are the maintainer's
(ac33c6b8/ca9120b1, JIT on). The census rows in the Context were MEASURED with a throwaway
probe on ca9120b1 that was not kept (§10, J5-0, specifies it). Every cost in §11 is ASSUMED unless it says
MEASURED.

# Compiled Machine blocks for segmented and V86 code (J5)

Decider: maintainer (2026-11-29), accepting every recommended answer (Q1-Q12).

## Context

J1-J4 compile one class: Flat32, protected, CPL 0 or 3, paged or not, through the ordinary
walk, plus the CLI, STI, IN, OUT, PUSHF, POPF and MOVS/STOS/LODS singletons of xj-to9.79 and
xj-to9.76. E2 (`vm/legacy/compiled.rs:1404`) refuses every other segment class before any
other entry test. In the embedder that refusal is now the largest interpreted block:

| Embedder workload (JIT on) | Compiled share | E2 "segment class" turns | E2 retired | Retired per turn |
|---|---:|---:|---:|---:|
| A protected-mode operating system booting | 50.3 % | 152 M | 208.5 M | 1.37 |
| A flat protected-mode game: its DOS-extender loader and real-mode calls before graphics | | 109 M | 231.6 M | 2.12 |

The JIT's paged phase runs at 18 M steps/s against the interpreter's 9.5 M.

**The turn shape bounds what compilation can reach.** If x of the boot's 152 M E2 turns retire
at most one instruction and every other turn retires at least two, then
x + 2·(152 − x) ≤ 208.5, so x ≥ 95.5 M. At least 63 % of those turns are one-instruction
turns, and they retire at least 46 % of E2's instructions: singletons (far transfers, INT, IRET,
segment loads that end a block, IOPL-sensitive instructions), one-step turns, or blocks of a
class whose lift takes one instruction (Checked, below). Compiling ordinary blocks reaches at
most the other 54 %, and the turn count barely moves. The game's 2.12 gives no such bound.
So J5 starts with a census (J5-0, §10) and treats one-instruction turns as part of its scope.

### What the interpreter does with non-flat code (ca9120b1)

| Piece | Where | What it means for compiled code |
|---|---|---|
| Classes | `legacy::derive_context` `legacy.rs:261-409` | **Direct**: real mode with every cache in its reset-style form (base = selector << 4, limit FFFFh, 93h/9Bh). **Flat32**. **Segmented**: protected, 286 or 386, CS a code segment, every other cache unusable or a present code or data descriptor. **Checked**: everything else, which includes big real (a real-mode cache kept from protected mode) and **V86** (`virtual8086_context` `:461`) |
| Segmented lift | `flat32::specialize_segments` `vm/legacy/flat32.rs:369` | Each `Address` becomes `SegmentedAddress` with a `SegmentAccessProof` (lower, upper, base) baked from the cache at lift (`legacy.rs:1713-1757`). A segment the block reloads keeps a live `Address` for its later operands |
| Live check | `legacy::access` `legacy.rs:1655-1709`; `virtual8086_access` `:517` | Type, whole-operand limit, expand-down with the B bound, unusable. V86: offset + size − 1 ≤ FFFFh, linear = (selector << 4) + offset |
| Checked blocks | `vm/legacy.rs:548` ("Checked one-instruction blocks") | Unpaged V86 and big real lift **one instruction per block** |
| Walks | `BlockWalk` `interp/legacy.rs:2913` | Unpaged Segmented: `Direct` (the ordinary walk); paged Flat32, Segmented and V86: `Paged`; Direct real mode: `Shared`; far transfers, INT, IRET, CLI/STI/PUSHF/POPF in V86: `Protected` singletons |
| Ordinary ops | `flat32_ordinary_op` `interp/legacy.rs:2793` | `Address`, `SegmentedAddress`, near `Transfer`/`Return`, `Loop`, `ReadSelector`, and DS/ES/FS/GS loads (`data_segment_load` `:2876`). An SS load ends the block |
| Segment load | `load_segment` `interp/legacy.rs:1604`; `reload_virtual8086` | Descriptor fetch, checks, accessed bit (`accessed`), cache load; `context_changed` |
| Identity | `LegacyContextStamp::reduced` `vm/legacy.rs:279` | Unpaged Segmented: reduced, but naming all six caches. Paged Segmented, Checked and V86: the complete stamp (selectors, tables, every cache). 9e6ed378 found the complete stamp forking 1.34 M keys in the boot, up to 1,417 at one address, while 16-bit and V86 transitions reloaded data segments |

### Census of the E2 refusals (MEASURED, synthetic guests)

A probe in the E2 refusal path (test-hooks class census) tallied each refused turn by regime,
class, operand size, PG, CPL, walk, instruction count, and whether each segment that the block's
address ops name has a nonzero base. It also counted the distinct segment-cache tuples (and
base tuples) seen at each block start. Release build, I80386 unless noted:

| Guest | E2 turns / retired | Shape |
|---|---|---|
| `machine32_loops segmix`, protected16, paged16-cpl3, paged-v86 and protected32seg alike (20,000 iterations) | 120,000 / 500,000 (4.2) | 4 ordinary blocks per iteration (1, 2, 11 and 9 instructions), 460,000 retired (92 %); far CALL and RETF singletons 40,000 (8 %), a third of the turns. The DS and ES loads sit inside the 11-instruction ordinary block. Every addressed segment (CS, DS, ES, SS) has a nonzero base |
| `farseg`, protected16 and paged-v86 | 100,000 / 160,000 (1.6) | Loads inside 2-4-instruction blocks; far CALL and RETF singletons are 40 % of the turns |
| `memory`, protected16 | one 5-instruction block, DS nonzero | |
| `memory`, `callret`, real16 | Direct class, `Shared` walk, 5-15 and 2-4 instructions | |
| Determinism guest (`machine_determinism`, I80486Dx, Background(50)) | 144,345 / 225,360 (1.56) | Paged V86 at IOPL 3: CLI, STI, PUSHF and POPF singletons 64,000 turns (44 %); one-instruction or one-step ordinary turns 48,000; multi-instruction ordinary blocks 32,000 turns and about 112,000 retired; INT 80 turns; paged Segmented CS.D = 1 code about 230 turns |
| Flat-game census guest (`machine_game_census`) | 9,285 / 9,345 (1.01) | 98 % real-mode code in the **Checked** class (FS and GS keep their protected-mode caches), one instruction per block. The 16-bit protected piece is about 120 turns |

At every block start, the synthetic guests ran under one base tuple (the game's 16-bit piece
saw two cache tuples at one address, with equal bases). That says nothing about a 16-bit
operating system whose shared code runs under many data segments. 9e6ed378's 1,417 stamps at
one address are the warning that such fan-out exists in the boot.

### Interpreted cost of the cells J5 targets (performance.md, ceiling study 2, MEASURED)

Host instructions per guest step, register / memory / callret / farcall / segmix / farseg:
`machine-protected16` 418 / 558 / 1025 / 560 / 946 / 1762; `machine-protected32seg` 418 / 558 /
1025 / 563 / 951 / 1778; `machine-paged16-cpl3` 592 / 878 / 1465 / 824 / 1458 / 2531;
`machine-paged-v86` 592 / 892 / 1491 / 725 / 1321 / 2089; `machine-real16` 285 / 365 / 496. J3+J4
compiled Flat32 with chaining: `machine-paged32-bg` 19.8 / 35.4 / 65.6 (decision-32 notes). An
unchained compiled turn costs about 500 (decision-31: 532 / 484 / 503).

## Decision

### 1. Principle

J5 adds no segmentation semantics. Compiled code completes an operand inline only where the
interpreter's own check (`legacy::access`, `SegmentAccessProof`, `virtual8086_access`) passes. Every
failure DEFERs at its instruction's start, and the interpreter re-executes the instruction and
raises #GP(0) or #SS(0) with its error code and evidence. The DEFER is exact for the reason J1
gives (decision-29), under decision-30 §3's compiled-fallibility rule: an instruction that holds
a check after its first commit is not lowered. Segmented code compiles to linear addresses. Those
enter the same probe and view as Flat32 (decision-32 §3), so paging, A/D, #PF, A20, SMC tags and
in-process devices are unchanged.

### 2. What J5 admits and what it leaves interpreted

| Admitted (by stage, §10) | Stays interpreted |
|---|---|
| Segmented ordinary blocks, unpaged and paged, CS.D 0 or 1, CPL 0 or 3 (J5a) | CPL 1 and 2, as decision-32 Q5 |
| DS, ES, FS and GS loads inside those blocks, through a helper (J5b) | SS loads (they end the block and arm the shadow; SDM Vol 3A §7.8.3 p. 7-8) |
| Paged V86 ordinary blocks; the CLI, STI, PUSHF and POPF singletons at IOPL 3 (J5c) | Far CALL, JMP, RET, IRET, INT n, INTO, BOUND, gates, task switches, LOADALL, ARPL/LAR/LSL/VERR/VERW, descriptor-table instructions: singletons, as in J3+J4 |
| Real-mode Direct blocks on the 386 and 486 (J5d, conditional) | V86 IN, OUT, INS and OUTS: V86 always consults the TSS I/O permission bit map and never IOPL (SDM Vol 3B §23.2.8.1 p. 23-11; 80386 PRM §15.5.1 p. 15-9) |
| | Every 80286 context (decision-23 §8; decision-27 §6) |
| | Checked one-instruction blocks: unpaged V86 and big real (Q8) |
| | VME, VIF and VIP: no catalogued model has CR4 (deferred.md, "Remaining V86"). V86 INT n is either the IDT delivery of method 1 (IOPL = 3) or #GP to the monitor (IOPL < 3) (SDM Vol 3B §§23.3.3-23.3.3.2 pp. 23-16-18) |

E2 becomes: the class is Flat32, or Segmented with the regime Protected (J5a), or Checked with
the regime V86 and the walk `Paged` (J5c), or Direct with the regime Real (J5d); CPL 0 or 3; and
the model is not an 80286. The rest of E1-E10 is unchanged.

### 3. How compiled code forms a linear address

- **Data segments (DS, ES, FS, GS, SS) are read live** (Q1). The lowering of `SegmentedAddress`
  and of `Address` is one rule: it loads the segment's cache from `CpuState` (base and limit in
  one 64-bit load, attributes and the unusable marker in one 32-bit load) and computes
  `legacy::access`'s passing set (`legacy.rs:1663-1690`), the cached-rights subset of SDM Vol 3A
  §6.3 pp. 6-4-6-5 and 80386 PRM §§6.3.1.1-6.3.1.2 pp. 6-3-6-5:
  - unusable → DEFER;
  - type: a read needs a data segment or a readable code segment, a write a writable data
    segment. CS-override reads of execute/read code are common in 16-bit code (SDM Vol 3A
    §3.4.5.1 p. 3-13);
  - limit: expand-up `offset + size − 1 ≤ limit`; expand-down (data, E set)
    `offset > limit` and `offset + size − 1 ≤ (B ? FFFFFFFFh : FFFFh)`;
  - linear = (base + offset) mod 2^32.

  The baked `SegmentAccessProof` of a data segment is ignored by compiled code. It equals the
  live rule whenever the proof holds, and the lowering is then independent of which identity
  lifted the IR. That is what lets one unit serve every data segment (§4). The cost is about 8
  host instructions per access over a baked check (§11).
- **CS is baked from the key** (Q2). Branch-target `Execute` checks and CS-override operands
  use the IR's CS proof (`check_target`) as constants: two compares against immediates and an
  add.
- **16-bit wrap is already in the IR.** Effective addresses with a 16-bit address size, SP
  arithmetic with SS.B = 0 (`stack_offset`, `lift/legacy.rs:1387`) and IP arithmetic are masked
  to FFFFh by the lift, and 16-bit register writes merge. The check therefore sees the wrapped
  offset: a word at FFFFh in a 64 KiB segment fails the limit, and the interpreter raises the
  fault.
- **4 GiB wrap.** A sum that wraps past 2^32 crosses a page, and the probe DEFERs, as decision-32
  §6 says for FS/GS.
- **V86** (J5c): linear = (selector << 4) + offset, the selector read live, with the
  `virtual8086_access` limit (80386 PRM §15.1.2 p. 15-2). The V86 caches hold the same base in
  their fixed form (`virtual8086_context` refuses any other), so the generic rule and the V86
  rule agree. J5c still lowers the V86 form so that it is the interpreter's function, op for op.
- **Real mode** (J5d): base = selector << 4 and the model-constant FFFFh gate of
  `segment_access`'s Direct arm (`interp/legacy.rs:432-445`; 80386 PRM §14.1 p. 14-1; SDM Vol 3B
  §23.1.1 p. 23-2), with the A20 mask in the key, as J2 bakes it.
- **Paging and A20** are untouched. The linear address enters J2's identity fill (PG = 0,
  A20 and the bus mask in the key and the view's `reconcile`) or the TLB view (PG = 1,
  decision-32 §3). An implicit supervisor access never happens in an admitted op, except the
  J5b load helper's descriptor read (§5).

### 4. Identity: what is keyed, what is checked at entry, what is read live

| Input | Compiled key | Entry check | Read live | Why |
|---|:-:|:-:|:-:|---|
| Regime (V86 included), class, CS.D, SS.B, address width, CPL, PG, A20, CR0.AM | ✓ | | | Existing `key_flags` bits (`compiled.rs:1083`); they select decoding and lowering |
| **CS cache** (base, limit, attributes) | ✓ (new, appended) | | | A lift input: the lift checks its fetches against CS, and `specialize_segments` bakes the CS cache into every near-branch target check (`check_target`, `lift/legacy.rs:1476`). Zero for Flat32, whose class implies it |
| DS, ES, FS, GS, SS caches | | | ✓ | §3. They change at every module call in 16-bit code; keying them would fork units the way 9e6ed378's stamps forked proofs |
| Selectors | | | ✓ | Read by `ReadSelector`; in V86 and real mode they are the base |
| IOPL, VM's IOPL tests, GDTR, LDTR | | | ✓ | Singleton entry (`system_entry`) and the J5b helper read them |
| Code translation | | ✓ (E10, via the proof or link) | | Unchanged from decision-32 |
| The interpreter's identity (stamp, context id) | | | | Private. It guards the proof that holds the unit's pointer, and a valid proof means the live caches equal the lift's. The compiled key does not name it |

`MachineBlockKey` (`cache.rs:71`) gains `code_segment: (u32 base, u32 limit, u16 attributes)`.
Flat32 keys carry zeros, so every J2-J4 unit keeps its key. The reduced and complete identities of
the interpreter do not change in J5 (Q12). A relift under a new identity gets a fresh memo
slot, which looks the Machine map up once (decision-32 Q7, implementation note 8). Because the
key does not name data segments, it finds the unit that the same code compiled under another
DS, and enters it without compiling. So the compiled tier adds no fan-out to the interpreter's,
and its compile cost follows distinct code, not distinct segment tuples.

### 5. Segment loads inside a block

- **J5a: DEFER at the load**, as J2-J4 do for Flat32 data-segment loads. The interpreter
  performs the load and runs the rest of the block. This is exact and costs the remainder at
  interpreted speed.
- **J5b: a load helper for DS, ES, FS and GS** (Q4). In protected mode the helper runs the
  interpreter's `load_segment` checks in a mode that cannot have an effect before it commits:
  - a null selector loads an unusable cache;
  - otherwise the descriptor's 8 bytes must be readable without a walk: the GDT or LDT limit
    passes, and with PG = 1 the descriptor's linear page hits the vCPU's `Tlb` with supervisor
    read rights (it is an implicit supervisor access), in RAM or ROM;
  - the type, RPL/DPL and present checks pass (the interpreter's own: SDM Vol 2B §4.3 MOV,
    Vol 3A §§6.3, 6.6, 6.7; 80386 PRM §17 MOV pp. 17-109-110, as `load_segment` cites them);
  - `accessed` has nothing to write: A is already set (SDM Vol 3A §3.4.5.1 p. 3-13).

  When all of that holds, the helper writes the selector and the expanded cache and returns.
  Otherwise it DEFERs at the load's start, having written nothing, and the interpreter raises
  #GP(selector), #NP(selector) or #PF, or sets A. A guest that edits a descriptor after the load
  keeps the old cache in both tiers (SDM Vol 3A §3.4.3 p. 3-8).
- **V86 and real-mode loads are inline** (J5c, J5d): the selector, and base = selector << 4.
  They cannot fault.
- **The block continues after a load.** Later operands of that segment were lifted as live
  `Address` ops, and the data segments are live anyway. The block returns with
  `RET_MACHINE_BOUNDARY | BOUNDARY_CONTEXT` (xj-to9.79's POPF path). The dispatcher then re-derives
  the context and the identity before the next turn, and the chain ends (§7). A load cannot
  change the class: a loaded data descriptor is present with S set, so a Segmented state stays
  Segmented (`legacy.rs:373-390`).

### 6. Far transfers, interrupts and IOPL-sensitive instructions

Far CALL, JMP and RET, IRET, INT n, gates and task switches stay interpreted singletons in J5
(Q5). They end blocks today, change CS (and so the unit's key), and carry most of the fault
surface. In `segmix` they are 2 of 6 turns per iteration and, by the farcall cell, about 3,550
host instructions per pair unpaged and 5,800 paged at CPL 3. That is the largest item left
after J5b (§11). A compiled far transfer is a later bead, and its census row is in J5-0.

V86 at IOPL 3 (J5c): CLI, STI, PUSHF and POPF are IOPL-sensitive in V86 (SDM Vol 3B §23.2.7
p. 23-10; 80386 PRM §15.4 p. 15-8). They become compiled singletons exactly as xj-to9.79 admits
them, extended to a 16-bit stack with SS read live. `system_entry`'s CPL ≤ IOPL test, read live,
is the V86 rule when CPL = 3. POPF's flag load is the interpreter's `privilege::load_flags`
with its V86 rule, and on the 486 the alignment gate precedes the stack access at CPL 3
(decision-32 §6). At IOPL < 3 the singleton is refused and the
interpreter raises the #GP to the monitor.

### 7. Chaining

Decision-31's chains apply unchanged inside a code segment:

- **Same-CS edges chain.** The edge key (`edge_key`, `compiled.rs:1100`) keeps comparing the
  flags and, with PG set, the linear page and bus frame. CS cannot change inside a chain, because
  every CS-changing instruction is an interpreted singleton that returns to the dispatcher. The
  target unit's key therefore names the same CS cache as the source's: the slot was filled from a
  turn under the source's CS.
- **Segment loads end chains** (BOUNDARY_CONTEXT, §5), so the dispatcher's identity is never
  stale when it next resolves. Compiled code reads the data and stack caches live, so for
  compiled code this is a bookkeeping rule. It is not one for a chained block's IR: the slot holds
  the IR of the turn that filled it, whose baked SS proof (and, unpaged, DS, ES, FS and GS proofs)
  describe that turn's caches, and a DEFER in the chained block walks the rest of that IR. A
  chained DEFER therefore walks on only while every proof of that rest is the one the live cache
  gives, and otherwise ends the turn at the deferred instruction (J5a notes 8 and 9).
- **SS loads, the STI and MOV SS shadows, and V86 POPF and STI** end turns as they do today
  (decision-31 chain-end reasons).

**2026-12-01 — accepted by the maintainer 2026-12-01.** MOV/POP DS, ES,
FS and GS in paged V86 and real-mode Direct units preserve the ordinary chain
edge, including when the load is the last instruction. With A20 off a Direct unit
keeps the boundary: its raw bus walk depends on every selector, and A20 is in the
unit key. The load explicitly tests the block class; a debug assertion checks the resulting canonical cache. These
loads retain paragraph bases and fixed bounds (SDM Vol 3B §§23.1.1, 23.2),
and paged V86 retains the live-segment identity (decision-20, 2026-12-01
amendment). Checked real states, retained or unreal caches, protected states,
far-pointer loads, CS/SS loads, far transfers, IRET and shadows keep their
existing boundaries. Ordinary epoch, budget, dispatch-word, interrupt and hook
checks apply to the preserved edge. This narrows §5 and invariant 2 below.

### 8. Determinism invariants

These carry over from J1-J4 and are checked by the same lockstep (state including every segment
cache and selector, RAM, retired counts, `StepRun`, the delivery log, `Tlb::entries_for_test`):

1. A compiled turn equals the interpreted walk of the same block: the same state, the same steps
   and the same fault ordinal. Every segment fault is raised by the interpreter after a DEFER.
2. Compiled code writes a segment cache only in the J5b helper, V86 and real-mode loads, each
   followed by BOUNDARY_CONTEXT. It never changes CS, CPL, IOPL, VM, CR0 or CR3.
3. Compiled code reads data-segment caches live and never relies on a proof's baked data bounds.
   Its only baked segment fact is the CS cache in its key.
4. An access that the live rule refuses, or that wraps past 4 GiB, or that misses the view,
   DEFERs before its instruction's first effect (decision-30 §3's fallibility rule).
5. No unit is entered by an 80286 context or at CPL 1-2, or from a Checked one-instruction
   block.

### 9. Code that changes (for planning)

| Place | Change | Stage |
|---|---|---|
| `vm/legacy/compiled.rs:1404-1428` (E2), `key_flags`, `machine_key` | The admitted classes of §2; `code_segment` in the key; the E2 census rows of J5-0 | J5-0, J5a-d |
| `cache.rs:71` `MachineBlockKey` | `code_segment`, appended | J5a |
| `interp/legacy/machine_jit.rs:12-74` `lowered_op`, `:102` `system_singleton` | `SegmentedAddress`, `Address` with `Execute` on CS, near `Transfer`/`Return` with a baked CS check, `LoadSegment` (J5b, through the helper), the V86 and Direct forms, and V86 singletons | J5a-d |
| `x86jit-cranelift/src/codegen/machine.rs:236` | The live rule of §3 (decision-32's FS/GS lowering, widened to expand-down, code reads and SS), the baked CS check, the V86 and real-mode forms | J5a, c, d |
| `interp/legacy.rs:1604` `load_segment`; `jit_abi/machine.rs` | A no-effect probe form of the load and its helper entry | J5b |
| `x86jit-bench/examples/machine32_loops.rs` | `-bg` variants of `machine-protected16`, `-paged16-cpl3`, `-protected32seg`, `-paged-v86` and `-real16` | J5a |
| `x86jit-tests/tests/legacy/machine_j5_segmented.rs` (new) | The lockstep witnesses of §12 | J5a-d |

### 10. Stages and done-when

| Stage | Content | Done when |
|---|---|---|
| **J5-0** | The census, test-hooks only, in the library's guests and in the embedder's test-hooks copy (boot and game). E2 turns and retired by regime, class, CS.D, PG, CPL, walk (ordinary or singleton, and the singleton's instruction class), instruction count (1, 2-4, 5-15, 16+), one-step turns; the nonzero-base segments a block addresses; distinct CS caches and distinct data-cache tuples per block start | Recorded in this record's implementation notes. It decides whether J5d and Q8's interpreter bead run, and orders J5b against J5c by their retired share |
| **J5a** | Segmented ordinary blocks, unpaged and paged, CPL 0 and 3, 386 and 486; data segments live, CS keyed; segment loads DEFER | The witnesses of §12 for J5a pass in every mode on both hosts, with compiled-retired > 0 at CPL 0 and 3, paged and unpaged. `machine32_loops` `-bg` `protected16`, `paged16-cpl3` and `protected32seg` register / memory / callret are ≤ 40 / 71 / 131 (2× J3+J4's measured cells). No Flat32 or Application cell is past the two-profile perf gate |
| **J5b** | The DS/ES/FS/GS load helper; BOUNDARY_CONTEXT | `segmix`: protected16 ≤ 400, paged16-cpl3 ≤ 600 (from 946 and 1458). `farseg` and the load witnesses pass. The DEFER census shows load DEFERs only for the causes of §5 |
| **J5c** | Paged V86 ordinary blocks; inline V86 loads; the CLI, STI, PUSHF and POPF singletons at IOPL 3 | `machine-paged-v86-bg` register / memory / callret ≤ 40 / 71 / 131, `segmix` ≤ 400 (from 1321). The determinism guest's V86 singletons are compiled at IOPL 3 and refused at IOPL 0 (`v86gp` unchanged within the perf gate) |
| **J5d** (if J5-0 shows real mode ≥ 10 % of the embedder's interpreted retired) | Direct real-mode blocks on the 386 and 486: `DirectStackAddress`, the fused push and the Direct data gate; inline real-mode loads | `machine-real16-bg` ≤ 40 / 71 / 131 (from 285 / 365 / 496). The `legacy_real*` and `legacy_a20` witnesses pass forced compiled |

After each stage, the embedder census (as decision-32 §8; a target, not a gate) records E2 turns
and retired, compiled-retired by class, and host instructions per retired instruction for the
boot and the game.

### 11. Expected costs (ASSUMED)

- **J5a cells.** Per step: J3+J4's measured cost, plus a·8 for the live check (a = accesses per
  step: 0 / 0.4 / 0.4), plus about 2 per near branch for the baked CS check. The estimates are
  register 20-25, memory 38-50 and callret 70-90, inside the gates. On `memory` against
  `machine-protected16` that is 11-15×.
- **`segmix` after J5b, protected16, per iteration of 25 retired:** compiled body (21
  instructions) about 250; two loads through the helper 300-600; the far pair interpreted 3,550;
  about four compiled turns at 500, 2,000. Total 6,100-6,400, or 245-255 per step (946 today,
  3.7-3.9×). Paged16-cpl3: the far pair is 5,800, total about 8,900, or 355 per step (1458 today,
  4.1×). The far pair is then 55-65 % of the cost: hence §6's later bead.
- **Live versus baked data checks** cost about 8 host instructions per access: 2-4 per step on
  these loops, against 3,550 per far pair. Keying data caches instead would save those and
  fork units per data segment (Q1).
- **The boot.** Compiling ordinary blocks reaches at most 54 % of E2's retired instructions, by
  the bound in the Context. Unless the census shows otherwise, J5 moves that workload by less
  than its loops suggest, and J5-0 is what replaces this sentence with numbers.

### 12. Witnesses

**Modes:** decision-30 §10's five (interpreter only; Forced; Delayed(1), Delayed(3); background
at T1 = 1, 3, 50; Scripted, which stays in the J2 class per decision-32 implementation note 10),
on x86-64 and ARM64, I80386 and I80486Dx. **Lockstep** gains Segmented, V86 and (J5d)
real-mode variants of the J2-J4 cases, plus:

- **a fault at every ordinal** for each segment cause: limit with sizes 1, 2 and 4 at
  `limit − size + 1 … limit + 1`; expand-down with B = 0 and 1 around `limit + 1` and the upper
  bound; a write to read-only data and to code; a read of execute-only code; a null DS or ES;
  #SS on push and pop at SP = 0, 1 and FFFFh and an SS limit below FFFFh; a word at FFFFh; IP
  wrap at FFFFh. Each for a load, a store, a push, a pop, a near CALL and a RET, with the error
  code compared;
- **segment loads** (J5b): DS/ES/FS/GS from the GDT and the LDT, a null selector, #GP(selector)
  for every type and privilege failure, #NP, an A bit clear (DEFER, then the interpreter's write),
  a descriptor page absent from the TLB, at CPL 3 with a supervisor-only descriptor page, and a
  descriptor edited after the load (both tiers keep the stale cache);
- **shared code under many data segments**: one routine called with 64 DS values. Units: one;
  compiles: one; results equal;
- **CS**: the same bytes reached through two code descriptors with different limits get two
  units, and a CS-override table read;
- **V86** (J5c): IOPL 0 and 3 for CLI, STI, PUSHF, POPF and INT n; IN and OUT with bit-map hits
  and misses (interpreted); paged V86 with A/D and #PF at every ordinal;
- **existing witnesses forced compiled**: `legacy_seg16`, `legacy_seg32`,
  `legacy_segment_blocks`, `legacy_census_386` (seg16 and seg32 forms, CPL 0 and 3),
  `legacy_string16` segmented, `legacy_ldt`, `legacy_privilege`, `legacy_v86`,
  `legacy_v86_round_trip`, `legacy_io_bitmap`, `link_witness`'s Segmented setups,
  `machine_determinism` and `machine_game_census`. `legacy_seg286` and `legacy_i286*` must show
  compiled-retired = 0.

## Options considered

| Choice | Options | Recommendation |
|---|---|---|
| Data-segment bases and limits | (a) live from the cache; (b) baked from the proof, every used cache in the key, plus an identity id in every chain edge; (c) base live, limit baked | **(a)**. One unit per code, chains independent of DS, about 8 host instructions per access. (b) forks units per data segment and needs per-edge identity compares; (c) still forks on limits |
| CS | (a) in the key; (b) live like the rest | **(a)**. It is a lift input (the fetch checks and the baked target checks), and a unit's CS never changes |
| Segment loads in blocks | (a) DEFER; (b) helper with no-effect checks; (c) end blocks at loads in the lift | **(a)** in J5a, **(b)** in J5b. (c) changes the interpreter's block shape |
| Far transfers | (a) interpreted singletons; (b) compiled exits through a helper | **(a)** in J5; (b) after J5-0 |
| V86 | (a) paged V86 ordinary blocks with the J5a lowering; (b) also unpaged V86 | **(a)**. Unpaged V86 lifts one instruction per block (Q8) |
| Real mode | (a) J5d gated on the census; (b) part of J5a; (c) never | **(a)** |

## Risks

- **One-instruction turns dominate.** By the Context's bound this is likely in the boot, and the
  synthetic guests show it (44 % singletons in the determinism guest, 98 % Checked in the game
  guest). Then J5a-c move the boot by less than their loops. Mitigation: J5-0 first, and Q8.
- **The live rule drifts from `legacy::access`.** A missed case (expand-down B, the unusable
  marker, a code-segment read) is a wrong result. Mitigation: one lowering derived line by line
  from `legacy::access`; the fault-at-every-ordinal sweep; all caches in the lockstep compare.
- **The load helper drifts from `load_segment`.** Mitigation: the helper is `load_segment` with
  an effect gate, not a second implementation, and its every refusal is a DEFER.
- **Interpreter relifts under the complete stamp** (paged Segmented, V86) stay as costly as
  today: each new stamp relifts its blocks before the memo's one-time lookup finds the unit.
  Mitigation: J5-0 counts relifts per million steps by class; Q12.
- **16-bit wrap.** It lives in the IR, and compiled code inherits it. Mitigation: the SP, IP and
  offset wrap witnesses at every ordinal.
- **The key grows by 10 bytes** and stays crate-private. The Application `BlockKey`, its hash
  stream and the frozen ABI do not change.

## Maintainer questions

| # | Question | Options | Recommendation |
|---|---|---|---|
| Q1 | Read data-segment caches (DS, ES, FS, GS, SS) live in compiled code, ignoring the IR's baked data proofs? Amends decision-27 amendment §1's "entry check (J5)" row | (a) live; (b) baked and keyed; (c) base live, limit keyed | **(a)**. One unit per code, no edge identity, about 2-4 host instructions per step |
| Q2 | Put the CS cache in `MachineBlockKey` (zero for Flat32)? | (a) in the key; (b) entry check against the live CS; (c) live like data | **(a)** |
| Q3 | Widen decision-32 §6's FS/GS lowering to the whole `legacy::access` rule (expand-down with B, readable code, SS) for every class? | (a) the whole rule; (b) keep the expand-up-data subset and DEFER the rest | **(a)**. CS-override table reads are routine in 16-bit code, and expand-down stacks DEFER on every access under (b) |
| Q4 | In-block DS/ES/FS/GS loads: DEFER in J5a, then a no-effect helper in J5b that completes only from an existing translation with A set? | (a) as proposed; (b) DEFER always; (c) the helper may walk and set A | **(a)**. (c) duplicates the interpreter's A-bit and #PF order |
| Q5 | Far CALL, JMP and RET, IRET, INT, gates and task switches stay interpreted singletons in J5? | (a) yes, a later bead from the census; (b) compiled exits in J5b | **(a)** |
| Q6 | Admit CPL 0 and 3 only? | (a) yes; (b) all CPLs | **(a)**, as decision-32 Q5 |
| Q7 | Exclude every 80286 context? | (a) yes; (b) admit the 286 Segmented class | **(a)**. Decision-23 §8 and decision-27 §6 keep the 286 interpreted, and its 24-bit bus, LOADALL and MSW rules have their own witnesses |
| Q8 | Unpaged V86 and big real lift one instruction per block (Checked), so compiling cannot help them. Open an interpreter bead for multi-instruction blocks in those states (proofs keyed by their caches, as Segmented's are), decided by J5-0? | (a) a separate bead, gated on the census; (b) part of J5; (c) no | **(a)**. It changes the interpreter's identity (decision-20 territory), and the game guest shows its shape |
| Q9 | Real-mode Direct blocks (J5d): only if J5-0 shows ≥ 10 % of the embedder's interpreted retired in real mode? | (a) gated; (b) unconditional; (c) out of J5 | **(a)** |
| Q10 | Replace decision-27 §6's J5 done-when ("a measured workload needs it") with §10's per-stage gates, and the embedder census as a target, not a gate? | (a) as proposed; (b) a retired-share gate on the embedder | **(a)**, as decision-32 Q10 |
| Q11 | Stage order J5-0 → J5a → J5b → J5c (→ J5d), with J5c before J5b if the census puts V86 ahead? | (a) census-ordered; (b) fixed a, b, c | **(a)** |
| Q12 | Reduce the paged Segmented and V86 interpreter identities to what their lifts read, as 9e6ed378 did for paged Flat32? | (a) a separate bead from J5-0's relift census; (b) part of J5a | **(a)**. J5 is correct without it, and the identity rules are the interpreter's |

## Consequences

- 16-bit and 16:32 protected code, paged V86, and conditionally real mode compile through the
  same probe, view and chains as Flat32. The interpreter stays the reference for every
  segmentation fault, every descriptor load it does not complete, and every far transfer.
- `MachineBlockKey` gains the CS cache. The codegen's segment check becomes one lowering for
  every class. `load_segment` gains a no-effect probe form (J5b).
- What is left after J5 is named and counted: far transfers, Checked one-instruction states
  (Q8), V86 port I/O, and complete-stamp relifts (Q12).
- Revisit if J5-0 shows E2's multi-instruction share below about 30 % of its retired (then Q8
  and the far-transfer bead come first), if the J5a cells miss their gates by more than 2×, or if
  a 16-bit workload shows units forked by CS.

## Implementation notes (2026-11-29, J5d, proposed record diff)

Recorded while implementing J5d (bead xj-to9.102) before J5a-c, so §4's `code_segment` and the
CS-aware return ring land here first. None changes an answered question.

1. **What E2 admits (§2).** A real-mode Direct block whose walk is the Shared one (the
   multi-instruction walk `resolve_direct` lifts, marked by its `SharedWalk` op), on the 80386
   and the Intel486 (generation I386), whose first instruction the lowering completes: a block
   that would defer at its entry on every turn is never compiled (`machine_jit::direct_block`).
   Real mode is CPL 0 and unpaged. The one-instruction Direct-walk blocks stay interpreted:
   A20 off with a selector above F000h (the masked-bus lift), pages that self-modifying code
   rewrote (`smc_pages`), and instructions outside the shared set. So do the 80286 and the
   twenty-bit models, big real and every other Checked real-mode state: their lifts end blocks
   in near `Transfer`/`Return` ops and checked LOOP targets that J5a's near-transfer lowering
   would have to complete first, so they are not "the same machinery" (a follow-up bead,
   beside Q8).
2. **The key and the bus address (§4).** `MachineBlockKey::code_segment` (base, limit,
   attributes) is appended; Flat32 keys carry zeros. A Direct block names its reset-style CS
   cache. A Direct block's `guest_start` is its IP, so its bus address is formed from the CS
   base plus the IP before the A20 and bus masks (`code_linear`, SDM Vol 3A §3.4.3); Flat32's
   base is zero. That one address is the key's `physical_pc`, the unit's source span (the code
   tag a store to those bytes meets), the memo slot's bus for chain fills and the demotion
   page. The rest of what the real-mode lift reads is keyed: regime, class (which proves
   CS.D = 0, SS.B = 0 and every cache in reset form), A20 and the model. Given the bus address,
   the IP and A20 determine the CS base (a base is below 100000h, so two bases never alias
   under the A20 mask); `code_segment` names it as well, and on its own keeps two code
   segments with the same IP and extent apart.
3. **Address formation (§3).** The Direct lift already forms every operand: the gate
   (`SegLimitCheck`, the model-constant FFFFh limit) and selector << 4 + offset, the offset
   masked to 16 bits by the lift; the stack through `DirectStackAddress`. Compiled code defers
   when offset + size exceeds 10000h (the interpreter raises #GP or #SS, 80386 PRM §14.6 Table
   14-1), reads every selector live, and sends the linear address through J2's identity view,
   whose fill applies A20 and the model's bus mask (`physical_span`); the view's `reconcile`
   empties it when A20 changes. The fused stack headers and the walk marker lower to nothing
   (the ops they stand for follow them). The compact LOOP/LOOPE/LOOPNE/JCXZ (`LoopCx`) shares
   the Flat32 LOOP lowering with a CX count; a LOOP whose constant target lies past FFFFh holds
   the CS limit check and stays interpreted.
4. **Segment loads (§5) are not compiled in J5d.** A load is a shared helper op
   (`lift::legacy::shared_helper`), so a block holding one, like a block holding a far
   transfer, PUSHF/POPF, ENTER/LEAVE or BOUND, gets no walk marker and takes the ordinary
   Direct walk (`execute_instructions`), which J5d does not admit. That walk reports a context
   change at the block's end after an in-block load (`reload_continues`), so admitting it needs
   §5's `BOUNDARY_CONTEXT` at every exit after a load, a deferred suffix included: J5b's
   machinery, for a follow-up bead. A first cut lowered DS/ES/FS/GS loads inline; review found
   no admitted block can hold one, and it was removed.
5. **Flag order.** The Shared lift does not move an instruction's flag writes past its store,
   as every one-instruction Machine lift does (`defer_store_flags`), so a read-modify-write
   would commit before its fallible store. The unit is compiled from a copy with that move
   applied per instruction (`direct_unit_ir`); the interpreter keeps its IR and restores the
   flags of a faulting instruction itself. Both leave the same state.
6. **The DEFER suffix.** The Shared walk starts at a block's first op, so a defer at ordinal
   c > 0 walks a suffix block of the remaining instructions (the same ops, temporaries and
   walk marker), kept per block and ordinal in a 16-entry per-vCPU table so a block that
   defers at the same instruction every turn builds it once. The armed in-block hook is
   rebased to it (`device::rebase_armed`), so device transfers report the positions the whole
   block's walk reports.
7. **The return ring.** A ring frame names an IP, which names the same code only in the same
   code segment. CS changes only between compiled turns (every CS load is interpreted), so a
   turn under another CS base empties the ring; Flat32's base is always zero.
8. **IN and OUT** lower inside a Direct block (no IOPL test in real mode, SDM Vol 2A IN,
   "Real-Address Mode Exceptions") through `in_block_port`, which already counts the
   instructions before the port. A deferred port that a device serves in process asks for the
   run's hook (`ports_wanted`), as `singleton_admitted` does.
9. **What stays interpreted:** blocks on the ordinary Direct walk (note 4), and in admitted
   blocks (an unconditional defer at the instruction) STI, string instructions, INT n, HLT,
   locked operands (XCHG with memory), CR moves and every mode switch. CLI lowers.
10. **Measured** (`machine32_loops` `machine-real16-bg`, release, macOS arm64, host
    instructions per step, register / memory / callret): 21.0 / 37.0 / 64.2, steady over three
    rounds of 2 M iterations (a first round, which tiers up, 38-51 / 37.0 / 64.2). Gate 40 /
    71 / 131 (from 285 / 365 / 496). The Flat32 `-bg` cells moved by -1 to -2 % (paged32-bg
    19.21 / 32.21 / 65.02 to 18.81 / 31.80 / 63.81); interpreted `machine-real16` +0.1 to
    +0.25 %. `real16_loops`: the 80286 and 80386 paths within ±0.3 %; the twenty-bit paths
    +0.6 % (ip-boundary-64), +0.4 % (smc-next-64) and -1.0 % (smc-rmw-64), and
    application-real16 +0.4 to +0.5 %, a path no changed code reaches, so code layout: J5d
    adds nothing to any Real16 or twenty-bit turn (the compiled path is reached only from the
    Machine dispatcher's compiling runs).
11. **Witnesses.** `machine_real_mode` (new): every program in lockstep with the interpreter
    on the 80386 and the Intel486, A20 on and off, Forced, Delayed(1), Delayed(3) and
    background T1 = 1, budgets 1, 2, 7, 64 and 1000 and every first budget 0-9, chains off;
    the stack-wrap sweep at SP 0-5, FFFDh-FFFFh; SMC stops; the 80286 and 8086 compile
    nothing; a routine on another page rewritten by a store between calls (CS = 100h), and
    one IP in two code segments. `legacy_real*` and `legacy_a20` honour `X86JIT_TEST_MACHINE_JIT=forced` through
    `support/machine_forced.rs` and pass; most of their witnesses run one or a few steps per
    call, below a block's instruction count (E4), so few of them enter a unit: under forced,
    `legacy_real` 3 of 58 tests (63 units), `legacy_real_sp_wrap` 1 of 14, `legacy_a20`,
    `legacy_real_parity` and `legacy_real_exceptions` none (`X86JIT_TEST_MACHINE_COVERAGE`).
    The real-mode compiled coverage is `machine_real_mode`'s.
12. **J5-0 census, the game guest** (`machine_game_census`, after J5d): E2 is 3,240 turns and
    9,345 retired (0.6 % of the run); big real (Checked) is 98.1 % of it and Direct real mode
    none, so J5d compiles none of the guest's real-mode piece. Its 2-4-instruction big-real
    blocks are the follow-up of note 1.

## Implementation notes (2026-11-29, J5e, proposed record diff)

Recorded while implementing J5e (bead xj-to9.105): the follow-up of J5d note 1, on top of the
interpreter's multi-instruction unpaged Checked blocks (xj-to9.103) and its live-segment Checked
lift (xj-to9.104). It amends §2's "Stays interpreted" row for Checked one-instruction blocks: an
unpaged Checked state now lifts ordinary multi-instruction blocks, and J5e compiles them. None
changes an answered question.

1. **What E2 admits (§2).** An unpaged Checked block on its ordinary walk (`BlockWalk::Direct`,
   which `BlockWalk::for_checked` gives a block of `checked_ordinary` ops), in big real mode
   (regime Real: CR0.PE clear with a cache kept from protected mode, or a reset fetch) or in V86
   (regime Virtual8086, PG = 0), on the 80386 and the Intel486, whose first instruction the
   lowering completes, and whose bytes lie in one 4 KiB linear page (`checked_page`: the lift
   keeps a first instruction that straddles a page, whose bus span under A20 off at the 1 MiB
   wrap would not be one span). The one-instruction Checked blocks (retries, task
   continuations, Direct-shaped SMC pages, the test-only reference) take the Checked or
   Protected walk and stay interpreted. So do Checked protected-mode states (regime
   Protected), the 80286 (the LOADALL-style real-mode state) and paged V86 (J5c). Scripted mode
   keeps its J2 class.
2. **The key (§4).** Unchanged from J5d: `code_segment` names the whole CS cache (base, limit,
   attributes) of every non-Flat32 unit, so a big-real CS with a retained limit or CS.D = 1 keys
   its own units; regime, class, CS.D, SS.B, CPL, PG, A20 and CR0.AM are `key_flags`. The
   Checked lift bakes no data cache (xj-to9.103), so nothing else is keyed. The bus address is
   `code_linear` (the CS cache's base plus IP: a protected-mode base kept in big real mode, the
   reset base, CS << 4 in V86), never base 0. The shadow return ring is now emptied when any
   field of the CS cache differs from the one its frames were pushed under, not only the base:
   a real-mode mode switch can keep the base and change the limit, against which the
   continuation's lift checked its fetches. A `RET_LINK`'s slot (decision-31 §2.4) is filled
   only by an entry under the CS cache the link was left under (`Fill::admits`), which
   enforces §7's "the slot was filled from a turn under the source's CS": a delivery that
   retires nothing (an NMI, an IRQ, a fault through the IVT) can move CS between the leave
   and the entry, and in big real mode keeps CS's limit and attributes, so a handler at the
   same IP had the same key flags and would have been linked as the successor.
3. **Address formation (§3).** Every data, stack and code-segment operand of a Checked lift is a
   live `Address` check, lowered as the interpreter's own function for the regime, op for op:
   - big real: `legacy::access` with CR0.PE clear checks no rights and no expand-down (the
     unusable marker and the whole-operand limit of the live cache; SDM Vol 3B §23.1.1,
     decision-18 §1), linear = base + offset mod 2^32, the base read from the cache and never
     formed as selector << 4;
   - V86: `legacy::virtual8086_access`, offset + size − 1 ≤ FFFFh and linear =
     (selector << 4) + offset with the selector read live (80386 PRM §15.1.2 p. 15-2).
   A failure defers at the instruction's start and the interpreter raises #GP(0) or #SS(0). The
   linear address enters J2's unpaged view, whose fill applies A20 and the bus mask. A taken Jcc
   and a checked LOOP target are checked against the live CS cache (unusable, limit) as the
   interpreter's `target` does (SDM Vol 2A Jcc and LOOP/LOOPcc, "Operation"); LOOP's check
   precedes its count write, so a deferred LOOP has written nothing. A near JMP, CALL or RET
   carries the lift's `Address` execute check on CS. CS is the key's whenever a unit runs, and
   is read live like the rest. The Checked lift already moves each instruction's flag writes
   past its store (`defer_store_flags`), so no unit copy is needed (J5d note 5).
4. **What stays interpreted:** DS, ES, FS and GS loads (as in J5d: the instruction defers and the
   interpreted rest of the block performs the load, reports the context change and derives
   the class again); SS loads, far transfers, INT n, IRET, HLT, STI, strings, x87, locked
   operands, CR moves and mode switches (unconditional defers, or blocks of their own outside
   the ordinary walk). In V86, IN and OUT carry the TSS bitmap test (`Privileged`, never
   lowered: V86 consults the bitmap and not IOPL; SDM Vol 1 §20.5.2 pp. 20-4-5, 80386 PRM
   §8.3.2 pp. 8-5-6) and defer, and the IOPL-sensitive CLI, STI, PUSHF, POPF, INT n and IRET
   are singletons outside the ordinary walk. In big real mode IN, OUT and CLI lower as in a
   Direct block, IN and OUT through `in_block_port`.
5. **The DEFER suffix.** A deferred Checked unit's rest takes its ordinary walk from the
   instruction's op (`execute_instructions_from`, the V86 pass in V86), with the armed in-block
   hook advanced to the ordinal, so a port the pass serves in process (`BlockPass::port`)
   reports the positions the whole block's walk reports. A deferred IN or OUT of a served port
   in a run without the hook asks for it (`want_port`, J5d note 8).
6. **Measured** (release, macOS arm64, host instructions per step). `machine32_loops`
   `machine-bigreal-bg` (new; DS, ES, FS and GS with 4 GiB limits) register / memory /
   callret: 21.0 / 37.2 / 70.4, steady over five rounds of 2 M iterations; with the fill's CS
   compare (note 2) 21.2 / 37.4 / 71.0, and `machine-real16-bg` 20.6 / 36.6 / 63.0 (gate 42 / 74 / 128,
   twice J5d's `machine-real16-bg`; interpreted `machine-bigreal` 485 / 641 / 1250).
   `machine_checked_timer` (`-bg` paths, new): big real 800.3 → 499.5, unpaged V86 821.4 →
   553.1; the routine's two ES loads defer every call, and V86's IN and OUT stay interpreted.
   Against 7e571aed: the compiled `-bg` cells (protected32, paged32, paged32-cpl3, real16)
   -1.6 to -3.2 %; the interpreted machine32_loops cells (protected32, paged32, real16,
   protected16, paged-v86) within ±0.01 %; `real16_loops`, all 144 cells within ±0.05 %.
7. **Witnesses.** `machine_big_real` (new): the `legacy_checked_blocks` programs (the timer loop
   with in-block ports, big real and V86 at IOPL 3, at every budget 1-64; ports of every
   outcome, MMIO, ES reloads, a store into the running block, V86 at IOPL 3 and 0; the
   unreal-mode entry with FS at 4 GiB and loads above 1 MiB, A20 on and off and switched by a
   port) in lockstep with the interpreter on the 80386 and the Intel486, Forced, Delayed(1),
   Delayed(3), background T1 = 1 and 3, eight budgets and a mixed schedule, chains off; #GP at
   every offset around a retained data limit above 1 MiB and past FFFFFFFFh (the linear address
   wrapping mod 2^32), for loads and stores of 1, 2 and 4 bytes with A20 on and off; #SS at
   every SP around 0 and FFFFh and around an SS limit of 7FFFh, for pushes, pops, CALL and RET;
   #GP at a taken Jcc and a taken LOOP one byte past a retained CS limit; a routine on another
   page rewritten through a CS-override store with CS base 10000h; the 80286's Checked real
   mode and a Checked protected-mode state compile nothing. Dropping the limit check or the
   CS target check fails them.

## Implementation notes (2026-11-30, J5a, proposed record diff)

Recorded while implementing J5a (bead xj-to9.99), after J5d and J5e. None changes an answered
question.

1. **What E2 admits (§2).** A protected-mode Segmented block (CS.D 0 or 1) on the 80386 and
   the Intel486 at CPL 0 or 3, on its ordinary walk (unpaged `BlockWalk::Direct`, paged
   `BlockWalk::Paged`), whose first instruction the lowering completes
   (`machine_jit::segmented_block`) and whose bytes lie in one linear page (`checked_page`;
   with PG = 1 `paged_entry`, now formed from the linear address). The 80286, CPL 1 and 2 and
   Scripted mode compile nothing. The admitted ops are the Flat32 set plus `Address` of every
   access kind, `SegmentedAddress` and the checked `Loop` (`segmented_op`); `SegmentedAddress`
   joined the fallible, non-committing ops of the compiled-fallibility rule.
2. **The key, the bus address and chains (§§4, 7).** As J5d and J5e left them:
   `code_segment` names the whole CS cache, and the bus address is `code_linear`, the CS base
   plus EIP. J5a adds the linear page to the two places that still took EIP for it: a paged
   block's one-page entry test (E9/E10, and its census refusal) and the chain edge's page
   (`edge_key`, at the chain start and at a `RET_LINK` fill). A CS base that is not page
   aligned makes EIP's page offset differ from the linear one.
3. **Address formation (§3).** A CS operand (a near JMP, CALL or RET's execute check, a
   CS-override read or write) lowers the lift's baked CS proof as constants
   (`jit_abi::machine::segment_proof`): offset ≥ lower (`u64::MAX` when the cached rights refuse
   the access) and offset + size − 1 ≤ upper, linear = base + offset. Every other operand,
   `SegmentedAddress` (whose data proof an unpaged lift baked) and live `Address` alike, is
   `legacy::access` with CR0.PE set, read from the live cache: base, limit and the attribute
   word with the unusable marker in three loads; the passing case of usable expand-up data
   (readable, writable for a write) or, for an execute check, usable code, with the whole
   operand within the limit, is tested inline (`expand_up_access`'s tag test); any other cache
   goes to a cold block with the whole rule: unusable; a read needs data or readable code, a
   write writable data, an execute code; expand-down data needs offset > limit and
   offset + size − 1 ≤ (B ? FFFFFFFFh : FFFFh); otherwise offset + size − 1 ≤ limit. A refusal
   defers at its instruction, and the interpreter raises #GP(0) or #SS(0). A taken Jcc and a
   checked LOOP target are checked against the live CS limit and unusable marker (J5e's
   `machine_code_target`; the class proves CS a code segment), LOOP's before its count write.
   SS is read live although the lift baked it (decision-20's amendment of 3cafeaee): the key
   names SS.B only.
4. **What stays interpreted:** DS, ES, FS and GS loads (the instruction defers; the
   interpreted rest performs the load and reports the context change), SS loads, far
   transfers, INT n, IRET, gates, task switches, the IOPL-sensitive and descriptor-table
   instructions and strings (singletons outside the ordinary walk; the Flat32 singletons of
   xj-to9.79 and xj-to9.76 stay Flat32 only), and in admitted blocks every op outside
   `segmented_op` (locked operands, x87, ENTER/LEAVE helpers, CR moves): an unconditional
   defer at the instruction.
5. **Layout.** A first cut computed the Segmented admission inline in the E2 test, and every
   compiled `-bg` cell (Flat32, real16, big real) rose by 0.2 host instructions per step
   (+0.5 to +1.1 %) with no change to the code they run; out of line (`segmented_admitted`),
   tested only for the Segmented class, the cells are back to their base values.
6. **Measured** (release, macOS arm64, host instructions per step, median of rounds 2-4 of
   2 M iterations, register / memory / callret). New `machine32_loops` cells:
   `machine-protected16-bg` 21.2 / 39.6 / 70.0, `machine-paged16-cpl3-bg` 21.2 / 39.4 / 69.8,
   `machine-protected32seg-bg` 19.0 / 37.4 / 67.8; gate 40 / 71 / 131 (interpreted 420 / 560 /
   1023, 523 / 739 / 1257, 420 / 560 / 1023). `machine-paged-v86-bg` (new, interpreted until
   J5c): 545 / 761 / 1339. The other workloads at 500 K iterations: segmix 793 / 956 / 797
   (interpreted protected16 924, paged16-cpl3 1153), farcall 438 / 495 / 441 (553, 686), farseg
   1751 / 2051 / 1766 (1739, 2083): the segment loads defer and the far pairs stay
   interpreted, J5b's and §6's items. Against f5e99b82: the Flat32 `-bg` cells (protected32,
   paged32, paged32-cpl3), `machine-real16-bg` and `machine-bigreal-bg` within ±0.01 %; the
   interpreted cells (protected16, paged16-cpl3, protected32seg, paged-v86, protected32,
   paged32, real16) within ±0.02 %; `real16_loops`, 140 of 144 cells within ±0.08 %, and the
   twenty-bit smc-rmw-64 paths −1.2 to −1.3 %, a path no changed code reaches (as J5d
   note 10). `machine_game_census`: compiled 99.4 % of 1.62 M retired; E2's segment-class
   refusals are 135 turns and 135 retired, every one a one-instruction singleton (segment
   loads, CR moves, a far transfer), 75 of them Segmented.
7. **Witnesses.** `machine_j5_segmented` (new): a program of DS and ES reads, writes and
   read-modify-writes, FS expand-down data (B = 0 and 1), GS a readable code segment read as
   data, CS-override table reads, register and memory pushes and pops, a near CALL and RET, a
   Jcc loop and a LOOP, with CS base F00h (EIP 100h at linear 1000h), in 16-bit and 16:32
   code, with expand-up and expand-down stacks of SS.B 0 and 1, in lockstep with the
   interpreter on the 80386 and the Intel486, paged and unpaged, CPL 0 and 3, Forced (chains on
   and off), Delayed(1), Delayed(3), Scripted(7) and background T1 = 1 and 3, at budgets 1, 7
   and 1000 and first budgets 0-3, with compiled-retired, chains and CPL-3 retired asserted
   per setup; #GP(0) at every byte around DS's limit, FS's expand-down limit and its FFFFh
   bound (B = 0; B = 1 wraps the 16-bit offset), loads and stores of 1, 2 and 4 bytes; #SS(0)
   on PUSH, POP, CALL and RET at SP 0, 1, FFFFh and around the limit of each stack form;
   #SS(0) for BP- and EBP-based operands (SS by default) walked across an expand-down SS's
   limit (B = 0 and 1) and an expand-up SS's, and #GP(0) for the same walk with a DS override,
   in 16-bit code, 16:32 code and 16:32 code with 16-bit addresses (67h), the walk's accesses
   before the edge completed compiled; the program also in a conforming CS of DPL 0 at CPL 0
   and 3, and its 16:32 form with 16-bit BX/SI/BP operands;
   #GP(0) for a null ES, a store to read-only DS, a store to code through GS and through CS, a
   read of execute-only code through CS, and a near JMP, a taken Jcc and a taken LOOP past the
   CS limit (each deferred by its segment check); DS based above 1 MiB with A20 on and off; a
   routine on another page rewritten through ES before each call, with CS base F00h; two code
   descriptors with one base and different limits alternated by far JMPs compile more units
   than one (the CS cache in the key, the ring and fill guards across each change); one routine
   under 64 data segments compiles as often as under one; the 80286 and CPL 1 compile
   nothing. Baking DS proofs, dropping the slow-path defer or dropping the CS target checks
   fails them. `legacy_seg16`, `legacy_seg32` and `legacy_segment_blocks` honour
   `X86JIT_TEST_MACHINE_JIT=forced` through `support/machine_forced.rs` and pass; the whole
   legacy suite passes forced and scripted, `machine_determinism` and `machine_game_census`
   unchanged.
8. **Fix: a chained block's deferred rest (§7).** The first landing (026918b6) broke an
   embedder's operating-system boot and a DOS-extender launch: a POP DS in 16-bit CPL-3 code
   raised #SS(0) under the JIT and none interpreted. A chained target's IR is the one its slot
   was filled with (`MachineTarget::ir`), lifted under the caches of that turn. The key does
   not name DS, ES, FS, GS or SS (Q1), so a unit entered under another stack (or after a
   segment load) chains through slots filled under the old one. Compiled code reads those
   caches live and stays exact, but a DEFER in the chained block walked the rest of that stale
   IR, whose baked SS proof (and, unpaged, DS, ES, FS and GS proofs) described the old caches:
   the POP DS, deferred as a segment load, was checked against the other stack's limit.
   Flat32's IR bakes no cache that varies, so J2-J4 never met it. Now a DEFER in a chained
   Segmented block ends the turn with its completed prefix and RIP at the deferred instruction
   (`Vcpu::chained_defer`, as a STOP does), and the next turn resolves the block there under
   the live identity (since note 9 only when a proof of the rest is stale). The witness
   (`a_chained_block_defers_under_the_live_segment_caches`):
   a routine called under one SS, then under a second SS with ESP 00508E7Eh (SP past the first
   one's limit, the upper half non-zero), whose chained block pops AX and DX compiled and
   defers at POP DS; the same after a DS reload, deferring at a locked XCHG, which exchanged
   at the old DS base; and `a_chained_pop_ds_reads_the_selector_from_the_live_stack`, a
   DOS-extender startup's shape: one call site reaching `push bp; mov bp, sp; push imm; pop
   ds` on a second stack of another base, where the stale proof read the selector at the old
   base, found zero and loaded a null DS, unpaged and paged, CPL 0 and 3, ESP's upper half
   zero and 0050h. All fail without the fix. The audit of the
   stack paths found nothing else: every SS operand's offset is the lift's (`stack_offset`
   masks SP by SS.B, 16-bit BP addressing is masked by the address size), compiled code reads
   no SP or BP bits the IR does not, ENTER, LEAVE and the fused stack headers are not lowered
   (they defer), and `DirectStackAddress` occurs in Direct lifts only.
   `a_16_bit_stack_ignores_the_upper_halves_of_esp_and_ebp` runs PUSH and POP of every data
   segment register, POP r16, near CALL and RET, RETF imm, [BP+x], [BP+SI] and ENTER/LEAVE
   with ESP's and EBP's upper halves non-zero under SS.B = 0, expand-up and expand-down.
9. **A chained DEFER walks on under unchanged proofs (xj-to9.108).** Note 8 ended the turn at
   every chained Segmented DEFER, stale or not, so a hot loop whose chained block holds a POP
   DS, a MOV Sreg or a locked operand paid a second turn, a resolve and a walk of the deferred
   rest on every iteration. What a Segmented lift bakes of the data and stack caches is exactly
   its `SegmentedAddress` proofs (`flat32::specialize_segments`: an unpaged lift's of every
   segment, a paged lift's of CS and SS, none of a segment an earlier instruction of the block
   reloads), and the interpreter's walk of such an operand reads only the proof. The dispatcher
   now compares each proof of the rest, from the deferred instruction on, with the one the live
   cache gives (`stale_proofs`, cold, after the chain's guard is dropped: it reads the IR the
   turn holds, not the slot's descriptor) and ends the turn only when one differs; otherwise
   the rest is walked in the turn as for any DEFER. CS cannot change in a chain, and the key
   flags are the edge's. A paged DS reload therefore walks on (its lift checks DS live) and an
   unpaged one ends the turn. Measured (release, macOS arm64, host instructions per step,
   median of rounds 2-4 of 2 M iterations), the new `popds` workload (PUSH DS; INC AX; JMP
   next; next: INC BX; POP DS; DEC DI; JNZ, the JMP chaining into the deferring block):
   `machine-protected16-bg` 891.9 -> 775.6 (−13.0 %), `machine-paged16-cpl3-bg` 1163.0 ->
   1026.2 (−11.8 %), `machine-protected32seg-bg` 897.1 -> 780.6 (−13.0 %); interpreted
   `machine-protected16` and `machine-paged16-cpl3` unchanged. The register, memory and callret
   cells of every Segmented, Flat32, real16 and big-real `-bg` path within ±0.01 %. A first cut
   that kept the caches in `MachineTarget` and tested them before the guard dropped raised every
   compiled `-bg` cell by 0.2 host instructions per step (one more instruction in the chain
   loop, from register allocation), as note 5's first cut did. A chained string result, which
   the edge already excludes (`STRING_EDGE`), is now a release check. Witnesses:
   `a_chained_block_defers_under_the_live_segment_caches` and
   `a_chained_pop_ds_reads_the_selector_from_the_live_stack` assert per variant (model, paged,
   CPL, data or upper half) that a chained DEFER ended its turn (`chained_defers[1]`), but the
   paged DS reload, which asserts none did; each such variant fails when the rest is walked
   instead (checked by reverting the end of the turn: 36 of 36 fail, the four paged DS reloads
   and the eight one-stack variants pass).
   `a_chained_defer_walks_on_under_an_unchanged_identity`: six calls through a chained block
   deferring at POP DS on one stack walk on in the turn
   (`chained_defers[0]` > 0, none ended) and the same block after MOV SS to another stack ends
   it, unpaged and paged, CPL 0 and 3, on the 386 and 486, in lockstep.
   `a_stale_proof_after_the_deferred_instruction_ends_the_turn`: after an ES reload (base 6000h
   to 6004h) a chained XCHG defers under a DS proof that holds while the only stale proof is a
   later MOV's ES one; unpaged the turn ends, paged (ES checked live) it walks on. It fails in
   lockstep when only the deferred instruction's proofs are tested.

## Implementation notes (2026-11-30, J5b, proposed record diff)

Recorded while implementing J5b (bead xj-to9.100), after J5d, J5e and J5a. It completes J5d note
4's follow-up. None changes an answered question; note 7 reports a gate miss for the maintainer.

1. **The protected-mode helper (§5).** `load_segment`'s checks are one function,
   `interp::legacy::protected_load`, with the descriptor read and the refusal passed in: the
   interpreter passes `descriptor` and `fault`, the helper (`machine_jit::segment_load`, entered
   through `jit_abi::machine::machine_segment`) a read that needs no walk and a refusal that
   writes nothing. The descriptor's doublewords are parsed by the interpreter's own
   `descriptor_cache`. Unpaged, the read is J1's access of RAM or ROM (A20 and the bus mask
   applied); paged, the page must hit the vCPU's `Tlb` (`paging::compiled_system_translation`:
   an implicit supervisor read at any CPL, SDM Vol 3A §5.6.1 p. 5-33, so any entry grants it),
   then its RAM or ROM frame. A page the helper read is filled into the compiled view, and later
   reads probe the view's supervisor read tag first (the view is a subset of the TLB and of the
   RAM and ROM regions, decision-32 §3). A doubleword across a page, a TLB miss, a device or a
   hole, a selector outside its table, a failing type, RPL/DPL or present test, and A clear
   (SDM Vol 3A §3.4.5.1 p. 3-13) defer at the load's start with nothing written. Otherwise the
   helper writes the selector and the cache as `install` does. The helper also serves Flat32
   blocks: there a DS or ES load must keep its cache flat (`legacy::flat32_cache`), because the
   interpreted walk ends the block after one that does not (`reload_continues`) and the
   lowering of later DS and ES operands assumes it; FS and GS loads keep the class.
2. **Real mode and V86 (§5) are inline**: in a Direct block or a big-real Checked block,
   `reload_real` on the 80386 (the selector, base = selector << 4, the unusable marker
   cleared, the limit and attributes kept; SDM Vol 3B §23.1.1, decision-18 §1); in an unpaged
   V86 block, `reload_virtual8086` (base = selector << 4, limit FFFFh, attributes 93h; SDM Vol
   3B §23.2 p. 23-5, 80386 PRM §15.1.2 pp. 15-2-3). Later operands read the cache live: every
   class already lowers its data operands from the live cache or selector (§3, J5a note 3,
   J5d note 3, J5e note 3).
3. **Real-mode blocks with loads compile (J5d note 4).** A Direct block that holds a shared
   helper op (a segment load, a far transfer, PUSHF/POPF, ENTER/LEAVE) takes the ordinary
   Direct walk (`execute_instructions`), and E2 now admits it there too
   (`compiled::direct_admitted`), from the Direct resolver only: the masked-bus lift (A20 off
   with a selector above F000h, not `raw_direct`) takes the same walk one instruction at a time
   and stays interpreted. On that walk IN and OUT are not lowered (the ordinary walk ends at a
   port exit; the Shared one serves the port in place), and a deferred rest takes the ordinary
   walk from the instruction (`execute_suffix`), whose REP iterations are steps that retire
   nothing. The unit is compiled from `direct_unit_ir` as on the Shared walk (J5d note 5).
4. **Exits after a load (§§5, 7).** The interpreted walk reports a context change where a
   block that loaded a segment ends (`BlockPass::commit`, `reloaded`), at a completion, a stop
   or an outcome of the rest after a defer. The compiled block that lowered a load returns
   `RET_MACHINE_BOUNDARY` with `BOUNDARY_CONTEXT` at every completion (a JMP, Jcc, LOOP, CALL,
   RET, indirect jump or fall-through), so it never chains or fills a link. A STOP after a
   completed load returns the walk result of the completed count with the context change, and a
   DEFER after one marks the rest's outcome changed when it ends with one (a failing rest
   reports none, as the whole walk's does); both are derived from the IR
   (`machine_jit::loads_before`): every instruction before the ordinal completed. The
   dispatcher then reselects the context and identity as after the interpreted walk. A load
   that changes the class is handled exactly that way: a Segmented state that a DS load makes
   Flat32, or a big-real Checked state whose DS reload makes every cache reset-style (Direct),
   runs the rest of its block's ops as lifted, in both tiers, and the next turn derives the new
   class. A Flat32 DS or ES load that leaves Flat32 defers (note 1).
5. **What stays interpreted:** SS loads, far transfers, INT n, IRET, gates, task switches (as
   before); a load whose helper defers (note 1); IN and OUT on the ordinary Direct walk; the
   80286, CPL 1 and 2, and Scripted mode's J2 class. The defer census gains four causes, "load:
   descriptor read", "load: fault", "load: accessed clear" and "load: leaves flat32": §5's.
6. **Measured** (macOS arm64, host instructions per step, median of rounds 2-4; base
   026918b6). New `machine32_loops` workload `segload`, the memory loop with `MOV DX,DS; MOV
   DS,DX` at its top (one load in the hot block, 7 retired per iteration), `perf` profile, base
   → J5b: `machine-real16-bg` 534.6 → 383.2, `machine-bigreal-bg` 717.1 → 306.6,
   `machine-protected16-bg` 804.8 → 338.6, `machine-paged16-cpl3-bg` 998.3 → 322.2,
   `machine-protected32seg-bg` 810.3 → 342.5 (interpreted, unchanged: 571.5, 638.2, 716.7,
   914.4, 722.5). `segmix`: protected16-bg 805.1 → 557.0 (release 795.0 → 556.5),
   paged16-cpl3-bg 965.3 → 599.5 (release 961.3 → 603.1), protected32seg-bg (release, before
   the view read of note 1) 798.6 → 590.2. `farseg` (release, before the view read):
   protected16-bg 1756 → 1631, paged16-cpl3-bg 2055 → 1773, protected32seg-bg 1771 → 1646.
   Flat32 and real-mode `-bg` register / memory / callret: release +0.4 / +0.4 / +1.2
   (protected32-bg 18.41 / 31.40 / 62.61 → 18.80 / 31.81 / 63.81, the same in paged32-bg and
   real16-bg), `perf` −0.2 / −0.2 / −0.6 (18.80 / 31.80 / 63.80 → 18.60 / 31.60 / 63.21): the
   two profiles disagree in sign, and moving the new E2 and STOP/DEFER code out of line or back
   to the base's left the release cells where they are, so the release delta is the code
   partition of the crate, as J5a note 5 found. A sample of `segload` on protected16-bg (before
   the view read) put 22 % in the reselection (`sync_class`, `derive_legacy_context`), 10 % in
   the next turn's resolve, 18 % in the helper's two descriptor reads through J1's access (the
   view read removes most of it: 405 → 349), 6 % in the per-turn Segmented admission scan
   (`segmented_admitted`, J5a) and the rest in the dispatcher's turn.
7. **The gate (§10).** `segmix` protected16 ≤ 400 is missed (557) and paged16-cpl3 ≤ 600 is
   met in the `perf` profile only (599.5; release 603.1). §11's estimate charged each compiled
   turn about 500; a turn that ends with `BOUNDARY_CONTEXT` also pays the interpreter's forced
   reselection, about 2,000 host instructions here, and the far pair stays interpreted (§6).
   Three follow-ups, for the maintainer: a block whose loads all left their register as it was
   (the same selector and cache: the common reload of the same data segment, and every load in
   `segmix`) need not end its turn, a bookkeeping change to §5's "the block returns with
   BOUNDARY_CONTEXT"; a reselection that, for a reduced identity whose class the load cannot
   change, compares the caches instead of deriving the context again; compiled far transfers
   (§6). **Amendment (maintainer, 2026-11-30):** the gate miss (557 / 599.5 against 400 / 600)
   is accepted as land-then-optimise; the reselection cost is follow-up bead xj-to9.110.
   **Amendment (maintainer, 2026-11-30, after xj-to9.110):** the §10 `segmix` protected16 gate
   is ≤ 530 instead of ≤ 400. 5801df40 measures 522.8; with both reloads replaced by NOPs and
   ordinary chaining the cell still costs 457.6, so 400 is out of reach of the load path.
   paged16-cpl3 ≤ 600 stands and is met (575.2).
8. **Witnesses.** `machine_j5b_loads` (new): a loop of loads by MOV, POP, LFS, LES and LGS, from
   the GDT and from an LDT whose descriptors lie in a supervisor-only page, across a page (a
   doubleword over the boundary) and in a read-only user page, a null DS, a descriptor whose
   A bit the program clears before each load, one it rewrites after loading it (both tiers keep
   the loaded cache, SDM Vol 3A §3.4.3 p. 3-8), and at CPL 0 paged a CR3 reload every eighth
   iteration (the descriptor pages miss), in 16-bit and 16:32 code, paged and unpaged, CPL 0
   and 3, on the 80386 and the Intel486, Forced (chains on and off), Delayed(1), Delayed(3),
   Scripted(7), background T1 = 1 and 3, budgets 1, 7 and 1000 and first budgets 0-3, in
   lockstep with the interpreter; the Forced runs complete most loads compiled ("boundary"
   chain ends) and defer only for §5's causes; #GP(selector) for a selector past the GDT and
   the LDT limits, a system descriptor, execute-only code and DPL 0 named with RPL 3, #NP for a
   segment not present, by MOV, POP and LES, after compiled instructions; one routine under 64
   data segments loaded in the compiled caller; Flat32 FS, GS, DS and ES loads that keep the
   class and a DS load that leaves it, then a Segmented block whose DS load makes the state
   Flat32 again; and INT 80h from ring-3 Segmented code through a DPL-3 gate to a ring-0 flat
   handler (the TSS's ring-0 stack) and IRETD back, paged and unpaged, 16-bit and 16:32, every
   mode with chains on, at budgets 1-1000, each run reaching its HLT with both the CPL-3 blocks
   and the handler compiled. `machine_real_mode`: a loads program in the J5d sweep (A20 on and
   off, every mode and budget), its blocks compiled with no defer. `machine_big_real`: the same
   loads in big real mode (with FS and GS unusable at entry too) and unpaged V86 in the J5e
   sweep, no defer; a big-real state whose DS reload makes it Direct. Skipping the A-bit gate,
   the Flat32 gate or the real-mode unusable reset fails them. `machine_j5_segmented`,
   `machine_j34_paged` and the whole legacy suite pass, forced and scripted. Under forced,
   `legacy_seg16` and `legacy_seg32` compare the state without the retry ledger's dead entries
   (past `mmio_parts_len`, which the interpreter's descriptor reads leave and a compiled load
   does not), and `legacy_segment_blocks`' warm-reload witness keeps its lift and reselection
   counts but not its count of interpreted blocks, one of which now runs compiled.
9. **On J5a notes 8 and 9 (rebased onto 661726f0).** A block that holds a lowered load never
   returns `RET_CHAIN`, so it never starts or continues a chain, but it can be a chain's
   target: a slot filled by a turn that entered it. When such a chained block defers after its
   load, `stale_proofs` reads the rest's `SegmentedAddress` proofs against the caches as they
   are after the load, which is exact: the lift baked no proof of a segment the block reloads
   earlier (its later operands are live `Address` checks), and every other baked proof names
   a cache the load left alone. A rest walked in the turn reports the load's context change
   (note 4); a stale rest now ends the turn with it too (`chained_defer` returns the completed
   count with `context_changed` where the block completed a load, as a STOP does). The J5a
   chained-defer witnesses deferred at a POP DS, which now completes compiled; they defer at
   a pair of XCHGs with the stack word instead (`locked_pair`: locked, so always deferred, and
   a no-op), before the POP DS, so the stale rest still holds the stack proofs of the BP
   operand, the POP DS and the RET, and their counters assert as before.
   `a_chained_block_defers_after_a_compiled_segment_load` (new): a chained block loads DS
   compiled, then defers at a locked XCHG, on one stack (walked in the turn) and after MOV SS
   to another (the turn ends), with a later DS operand that an unpaged lift bakes; in
   lockstep in every mode, unpaged and paged, CPL 0 and 3, on the 386 and the Intel486, both
   kinds of chained DEFER met and the load compiled. With the context change dropped from
   `chained_defer` the lockstep still holds (the next turn's resolve checks the identity
   itself), so this part is bookkeeping kept equal to the interpreted walk, not a witnessed
   correctness fix. 74858160's `real_mode_loader_mix_keeps_multi_instruction_turns` measured
   the loader's interpreted turns at 1.5 retired each; its segment-load blocks now compile, and
   what stays interpreted is the INT and far-transfer singletons (6,421 turns, 6,431 retired),
   so it asserts instead that every one-instruction interpreted turn is such a singleton and
   that compiled code retires more than four times what those turns do; a page stuck in the
   one-instruction lowering fails both, and its Checked-walk assertion is unchanged.
   Measured after the rebase (release, macOS arm64, host instructions per step, median of
   rounds 2-4): note 9's `popds` (its POP DS now completes compiled) protected16-bg 421.1,
   paged16-cpl3-bg 399.8, protected32seg-bg 425.2 (note 9: 775.6 / 1026.2 / 780.6); `segload`
   389.8 / 318.5 / 351.5 / 330.2 / 355.2 (real16, bigreal, protected16, paged16-cpl3,
   protected32seg); `segmix` 560.4 / 606.0 / 562.8; register / memory / callret protected32-bg
   and paged32-bg 18.60 / 31.61 / 63.21, real16-bg 20.82 / 36.82 / 63.63, bigreal-bg 21.41 /
   37.62 / 71.62, protected16-bg 21.41 / 39.82 / 70.64, paged16-cpl3-bg 21.43 / 39.63 / 70.43,
   protected32seg-bg 19.20 / 37.60 / 68.41.

## Implementation notes (2026-11-30, J5b reselection, xj-to9.110)

1. **Cost attribution (MEASURED).** Temporary instruction-counter scopes sampled one turn in
   128, calibrated in the benchmark process after warm-up; these probes are removed from the
   delivered source. In `segload` on the unpaged protected16 background path, approximate host
   instructions per sampled call were: context derivation 380, identity selection 310,
   resolver/link lookup including proof validation 460, compiled admission 380, and unit memo,
   TLB-view and executable-entry work 280. Combined reselection was about 870; the remaining
   boundary/outcome bookkeeping and next dispatch make up the rest of the roughly 2,000
   instructions attributed to the extra turn. The scopes perturb layout and are not an
   additive instruction accounting. On paged16-CPL3, steady reloads already use
   `reselect_recent`: no full derivation or `sync_class`, about 320 for reselection, 630 for
   resolve, 350 for admission and 260 for unit memo/entry. The existing recent-context and
   per-proof unit memos therefore already work, but the load's outcome still forces the
   slow completion epilogue and prevents consulting successor links before resolution.
2. **Exact completion shortcut (READ).** Generated code still returns
   `RET_MACHINE_BOUNDARY | BOUNDARY_CONTEXT` after a load and ends its native chain (§§5, 7).
   At that return only, `unchanged_load_context` compares the selected interpreter stamp
   against the live state. An unpaged Segmented stamp compares every cache, including SS;
   complete stamps compare caches, selectors and system state. A reduced Flat32 stamp also
   requires live Flat32 admission. Reduced Checked stamps fall back: their omitted data
   caches can change their class. A match discharges reselection and produces the existing
   ordinary completion result, whose successor links retain their identity, source and run
   checks. A mismatch keeps full reselection. No compiled key substitutes for a baked-proof
   check, and chained DEFERs retain `stale_proofs`. STOPs and deferred suffixes keep their
   existing outcome handling. Plain interpreted turns and completions without loads do not
   call the comparison. No accepted chaining or ABI rule changes.
3. **Correction to §5 (READ).** Its claim that a load cannot change the class is incorrect;
   J5b note 4 already describes the implemented behavior. A data reload can make Segmented
   become Flat32, or make a big-real Checked state Direct. Comparing an identity that omits
   the deciding caches cannot prove class stability. These transitions keep full reselection;
   the existing class-transition witnesses remain required. This records the correction,
   without changing the accepted execution behavior or the CS-override speed note.
4. **Witnesses (READ).** New reload-boundary sweeps separate the load and its successor so
   that successor proofs must be validated across turns: repeated selectors, alternating
   bases and limits, and descriptor edits between reloads. Both models, both CPLs, paging
   on/off, both code sizes, Forced/Delayed/background, chains on/off, budgets 1–24 and larger
   budgets are compared with the interpreter; compiled retirement and boundary completions
   are asserted. An injected interrupt between reload turns checks gate entry and return.
   The loader coverage witness now subtracts its warm-up compiled retirement.
5. **Cells (MEASURED).** Release, host instructions per step, 100,000 iterations,
   median of rounds 2–4, 10,000 warm-up iterations. Every sample keeps the benchmark's
   retired-count and result assertions. Entries below are before → after; a dash means
   the benchmark does not offer that workload on the path. The Checked path retains its
   original untagged boundary: it cannot use the comparison and pays no failed comparison.
   The appended `BOUNDARY_SEGMENT_LOAD` outcome bit identifies eligible load completions;
   POPF and other boundaries do not scan IR or compare stamps.

| Background path | register | memory | callret | segmix | segload | popds |
|---|---:|---:|---:|---:|---:|---:|
| protected32-bg | 18.62 → 18.66 | 31.65 → 31.62 | 63.22 → 63.22 | — | — | — |
| protected32-bg-nochain | 18.62 → 18.62 | 31.65 → 31.62 | 63.26 → 63.34 | — | — | — |
| paged32-bg | 18.63 → 18.72 | 31.65 → 31.63 | 63.23 → 63.23 | — | — | — |
| paged32-cpl3-bg | 18.63 → 18.63 | 31.43 → 31.43 | 63.03 → 63.18 | — | — | — |
| real16-bg | 20.83 → 20.89 | 36.87 → 36.87 | 63.65 → 63.74 | — | 390.03 → 260.79 | — |
| bigreal-bg | 21.43 → 21.43 | 37.72 → 37.68 | 71.65 → 71.67 | — | 318.48 → 318.85 | — |
| protected16-bg | 21.43 → 21.44 | 39.84 → 39.91 | 70.65 → 70.66 | 560.60 → 522.78 | 351.66 → 216.73 | 421.12 → 285.44 |
| paged16-cpl3-bg | 21.44 → 21.44 | 39.75 → 39.64 | 70.58 → 70.50 | 606.65 → 575.18 | 330.18 → 219.09 | 400.21 → 288.60 |
| protected32seg-bg | 19.22 → 19.22 | 37.70 → 37.62 | 68.53 → 68.51 | 562.98 → 523.47 | 355.45 → 213.75 | 425.23 → 283.96 |
| paged-v86-bg | 552.36 → 552.48 | 773.12 → 773.47 | 1362.79 → 1363.75 | 1060.33 → 1060.45 | — | — |

   **Gate limitation (MEASURED).** Paged16-CPL3 meets 600; protected16 still misses 400.
   A temporary control replaced the two protected16 `segmix` reloads with NOPs, preserving
   its 25 retired steps per iteration and allowing ordinary chaining. Even that control
   costs 457.64 instructions per step. The unchanged farcall control at a 25-step interval
   costs 440.67. Both diagnostic changes were removed. Load-boundary work alone does not
   reach the protected16 gate in these controls. No far-transfer lowering or accepted
   chaining rule is changed; broader work or a gate revision is **proposed, pending the
   maintainer**.
6. **Real16 gate (MEASURED).** Release, divisor 8, three rounds per process and three
   process pairs, alternating side order, all 144 cells. Every process and sample is included.
   140 cells are within ±0.3%; four `smc-rmw-64` cells are outside the gate:

| Path | Before | After | Change |
|---|---:|---:|---:|
| machine-i8088 | 7069.358 | 7139.455 | +0.992% |
| machine-i8086 | 7070.420 | 7139.026 | +0.970% |
| machine-nec-v20 | 7353.283 | 7422.092 | +0.936% |
| machine-nec-v30 | 7355.769 | 7422.139 | +0.902% |

   READ: these twenty-bit paths cannot enter the new compiled-load completion check.
   ASSUMED: the difference is generated-code placement; no disassembly attribution is claimed.
   The 0.3% gate remains unmet. No padding, unrelated refactoring or changes outside the
   allowed files were introduced to tune placement.
7. **Correctness and checks (MEASURED).** The three full `legacy` CI runs passed 1,549
   tests each (six ignored tests skipped), default, `forced` and `scripted:7`. After expanding
   the new reload sweeps to budgets 1–24 for every subject and both chain settings, the five
   new tests passed again in each environment (15 additional passes). Each Forced large-budget
   run asserts compiled retirement and at least 20 load-boundary completions; an always-
   deferring load cannot pass. Existing witnesses cover class changes, two 16-bit stacks with
   nonzero upper ESP, a defer after the load and stale proofs later in the deferred suffix.
   The loader's measured compiled coverage excludes warm-up, and the warm identical-reload
   witness observes 200 reselections per 100 iterations compiled, 300 interpreted, with no
   lifts in either case.

   Forcing the new acceptance condition true fails
   `reload_boundaries_revalidate_successor_proofs_unpaged_386`: alternating selectors,
   16-bit code, CPL 0, chains on, budget 3, call 6. Both live DS caches have base 6000h,
   but BX differs by 4444h (the difference between the fixture's 5678h and 1234h words).
   Restoring the comparison passes the expanded witness; the driver verifies byte-for-byte
   source restoration. The mutation and temporary probes are removed.

   `cargo fmt --check`, both requested clippy commands and all 147 script tests pass.
   Core library tests pass 631 with three ignored; backend library tests pass 190 with four
   ignored. Core's child-link witness initially used the default linker independently of
   Cargo; rerunning the full library binary with a rustc wrapper selecting the Nix-store
   clang passes. Every test command has a timeout, Cargo uses four build jobs, and nextest
   uses four test threads. The four new reload sweeps exceeded six seconds locally and are
   in the slow list; `test-tiers.py sync` generates the nextest change. No files outside the
   allowed scope are changed, and no accepted rule is amended. The performance gates in
   notes 5 and 6 remain unmet; this is a partial candidate, not a completed gate landing.

## Note (2026-12-01, accepted by the maintainer): LEAVE compiles in Segmented and Direct blocks

Decision-30 §3 lists LEAVE as compiled. The notes above that leave it interpreted in
admitted Segmented and Direct blocks no longer hold for LEAVE: its stack offset is masked by
the stack width of the context (SS.B), the read precedes both register writes, and every
refusal defers to the interpreter (xj-to9.129). ENTER stays a defer.

## Implementation note (2026-12-01, J5c remaining segmix cost)

**MEASURED:** `machine-paged-v86-bg` segmix is about 423 host instructions per
retired instruction against the stage's 400 ceiling. Removing one of its two
inline MOV segment reloads measured 422.97 → 422.70; removing both, and hence
their native boundary and redispatch, measured 378.83. Roughly 1,100 host
instructions per loop remain attributable to reloads and boundary redispatch;
reaching 400 requires saving about 575 per loop. MOV/POP segment cache writes
already inline; dispatcher re-entry remains work (xj-to9.137). The maintainer
accepted a ceiling of 430 for this cell on 2026-12-01; the rest of the stage is
unchanged.

## Same-level far CALL and RETF (2026-12-01, accepted by the maintainer 2026-12-01)

Segmented compiled units may complete direct and memory-indirect far CALL and
same-level RETF, including imm16, on the 386 and 486, paged or unpaged, at CPL 0
and 3. This extends the far-transfer admission of §6. Gates, task switches,
privilege changes, conforming descriptors, faults, devices and accesses without
an existing permitted translation defer to the interpreter without a helper
commit. Other accepted decisions remain unchanged.

The helper uses the interpreter's code-descriptor checks, stack-cache access
rules and SP adjustment. It proves every descriptor read, frame slot and any
accessed-byte write before committing. A paged descriptor access is supervisor;
frame accesses use the current CPL. A write requires an existing dirty
translation. A miss, a crossing slot, a refused descriptor or stack check leaves
architectural state and paging A/D bits unchanged. Re-execution retains the
interpreter's fault and access order. Sources: SDM Vol 3A §§3.4.3, 3.4.5.1,
5.6.1, 6.3, 6.8; Vol 2A §3.3 CALL; Vol 2B §4.3 RET.

After proof, the helper sets the accessed bit with the interpreter's byte-CAS
policy, writes a CALL's CS then return-IP slots, adjusts the SS.B-selected
pointer, installs CS and reloads RIP. It never changes EFLAGS. A successful
transfer clears the near-return ring; far returns use their own per-site slot.

Each far site owns an ordinary lifetime-managed link slot, used as a monomorphic
prediction. The existing `link_exit` hint also marks Segmented far candidates
at publication, keeping admission of other refused instructions to a field
check. Their context change continues to suppress interpreted successor links.
A far edge tags its link completion so ordinary same-CS
edges keep their existing comparison. The cold continuation packs its final
exit and ordinal into a distinct dispatcher result, preserving the ordinary
guard-drop and accounting path. The cold far edge checks the live RIP,
complete CS cache, context flags (including default sizes and class), FP mode,
word, epoch and remaining budget. A paged target also needs a previously fetched,
currently permitted TLB translation to its recorded linear page and bus frame.
A mismatch returns to the dispatcher and may refill the site. No helper refills
the source TLB. Data-cache inputs remain live. A chain that completed a far
transfer reports a context change before the dispatcher resumes; a later data
load cannot retain the pre-transfer selection. A taken far edge advances both
the position and the visible CS of the in-block device hook before a callee
access, preserving the interpreter's complete device request.

`machine32_loops farpair` supplies the paged 16-bit CPL-3 case: two data-segment
loads per pass, CALL to another LDT code segment, and RETF. Witnesses compare
state, stops, counts, RAM and paging translations at each budget boundary;
independent image checks pin the frame and accessed byte.
## Amended (2026-12-01, accepted by the maintainer, xj-to9.128): paged string singletons and chaining

Extend the existing Flat32 string singleton helper to
paged Segmented units at CPL 0 and 3, for MOVS, STOS, LODS, CMPS and SCAS, with
16/32-bit operand and address sizes and their repetition forms. The helper shares
the interpreter's segment checks and arithmetic flags. Each element commits only
after its operands complete; translation misses, rights, first dirty writes, page
crossings and device operands defer that element to the existing paged walk.
Comparison restart flags retain the interpreter's record across budget slices and
faults (SDM Vol 2B §4.3 REPE/REPNE).

Keep the ordinary chain's complete 64-bit edge comparison and its word, epoch
and budget checks. An unequal `STRING_EDGE` target enters an out-of-line cold
dispatcher; it validates the complete page/context identity, sets
`MachineTlb::budget` from remaining **steps**, and accounts steps separately from
retired instructions. A completed string may link to its successor. At the next
ordinary unit the cold dispatcher calls the unchanged plain loop; it retains all
string accounting outside that loop. Ordinary first entries and generated units
need no string bookkeeping beyond the earlier singleton budget store.

A partial string or deferred element returns to dispatch. The cold dispatcher
returns the final unit descriptor through the ordinary chain result; its walk
carries both counts.
Its interpreted
suffix owns every slow access, fault, retry and pending device result, as on
the ordinary chain; stale segment proofs still end the turn. Device hook
positions advance by both counts; the cold
edge recovers the published hook there, keeping its pointer out of the plain
loop's live registers. SMC and external requests retain the element/chain
boundary checks. This is a proposed amendment to the earlier `STRING_EDGE`
exclusion, not an accepted decision change.

String admission is the fallback after the ordinary walk test fails. The
ordinary result decoder and dispatcher keep their earlier representation and
code. A first-entry string ends its turn through the existing
`RET_MACHINE_STRING` arm and fills its outgoing link. An ordinary chain that
reaches a string uses the cold dispatcher, which continues after it and returns
`RET_MACHINE_STRING_CHAIN` with ordinary progress and the final descriptor.
A private stop drops resolver links before the next guarded lookup.
A per-vCPU flag is read only in the cold string-edge handler: a plain tail
that reaches another string returns that edge to its dispatcher. A separate
ordinary-tail result decoder keeps result construction out of a recursive call
graph. The plain loop retains its original interface and accounting registers.
String state occupies the tail of the owning compiled-state allocation, after
the unchanged ordinary state. The compiled TLB keeps its original size and
layout; the additional witness counters exist only with tests or `test-hooks`.
RAM-only screening stays in a string-only wrapper; the ordinary access helper
keeps its earlier code.
The cold edge uses the compiled helpers' non-unwinding native-call boundary.
The ordinary loop retains its existing unwind behavior; string dispatch's
cleanup and accounting remain behind that boundary.
