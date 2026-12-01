---
id: decision-20
title: >-
  Reuse legacy IR across protected and big-real context transitions (amends
  decision-18)
date: '2026-11-11 15:21'
status: accepted
---
## Context

The accepted xj-srh.4 acceptance addendum requires frequent protected/real USE16
transitions to retain reusable IR in the other context. Decision-18 §3 originally
keys blocks by a monotonically changing epoch and discards the entire namespace
at every context boundary. This amendment replaces that invalidation policy;
its architectural guard dimensions and interpreter-only execution boundary remain.

The same addendum requires big-real segment reloads to replace the selector/base
while preserving the cached descriptor limit and attributes, including a 4-GiB
data limit. Application Real16 remains the fixed application personality.

## Decision

Keep the monotone context epoch for observing state changes and instruction
boundaries. Intern each complete `LegacyContextStamp` into a vCPU-local stable
context identity and use that identity in `LegacyBlockKey` in place of the epoch.
The stamp retains every field required by decision-18 §3, excluding CR2 and live
IF/shadow/completion state. Returning to an identical stamp reuses its existing
namespace while retained; it does not clear either regime's blocks or relift them
wholesale.

Retain at most **16 contexts per vCPU** (`MAX_RETAINED_CONTEXTS`). The measured
firmware-style real/protected loop uses four contexts; sixteen allows a handful
of additional code/stack configurations while bounding retention under context
churn. Index complete stamps in a hash map for expected O(1) lookup. On a hit,
refresh recency using the context epoch. At capacity, evict the least recently
used context and drop all its instruction blocks before reusing its context ID.
Victim selection scans at most sixteen entries. Returning to an evicted stamp
relifts its instructions; returning to a retained hot stamp preserves its IR.

Revalidate fetched bytes, mappings and fetch policy on each new instruction;
perform segment access checks using current CPU state. Reuse does not cache a
permission verdict. An outstanding MMIO retry retains one instruction IR `Arc`
independently of evictable translations and completes that consumed instruction
when its full context stamp, IP and MXCSR mode match, even after context eviction.
The continuation is released on completion, abandonment or execution-state reset;
the sixteen-context eviction bound is unchanged. Explicit CR3 writes, including
equal-value writes, and epoch rollover still discard derived namespaces. Context
identities are private runtime data, never checkpoint state or a cross-vCPU
sharing contract. Paging remains refused.

Retain the legacy runtime segment-access boundary ahead of the fixed Application
Real16 lowering. After PE clearing, a real reload replaces the base with
`selector << 4` and preserves the cached inclusive limit and descriptor attributes.
The engine validity/reset markers retain their existing reload behavior.

**Authority and narrow reading.** Intel SDM **325462-092US**, Vol 3A §§2.2,
12.9.1–12.9.2 and Vol 3B §23.1.1 describe real-address translation and mode
switching. The **80386 PRM 230985-001**, §§14.1 and 14.5, pp. 14-1 and 14-4
(verified page images), describe ordinary 64-KiB real segments and the recommended
return sequence. Neither explicitly specifies what a later real-mode reload does
to a nonstandard inherited limit/attributes. Base-only reload with those values
preserved is the accepted engine contract; **AMD64 APM Vol 2 §4.1** explicitly
documents retaining both. This is not a claim of complete 80386 model fidelity.

## Consequences

A warmed real/protected USE16 round trip uses four complete context identities
and six instruction blocks. Isolation witnesses require no further lifts across
repeated transitions, unchanged IR ownership, new identities for changed hidden
caches, and byte revalidation for self-modifying code in both regimes. Existing
model, decode-IP, CS mapping, stack-size and permission isolation remains.

Distinct architectural stamps retain interpreter IR in at most sixteen context
namespaces; eviction removes the evicted namespace's blocks. This bounds the
contribution from context churn, not the number of instruction addresses within
one retained context. There is no cross-vCPU interner or new application cache
cost. Churn witnesses populate two blocks per context and assert both bounds;
a hot-context witness asserts IR ownership survives repeated cold insertions.
A rollover witness populates multiple namespaces and verifies removal before
context-ID reuse. Future paging must continue revalidating translation bindings
rather than treating a reused context identity as proof that a mapping is unchanged.

## Measured transition cost

Release interpreter-only `pe_transition_throughput`, rustc 1.98.1 on AArch64
Darwin, default core features, a 64-KiB Flat RAM map, paging off, and USE16 code
with a 16-bit stack. Each six-instruction round trip sets PE, far-jumps into
protected code, clears PE, and far-jumps to real code. After 100 warm-up round
trips, each of three samples executes 100,000 round trips: 200,000 PE changes and
600,000 instructions. The fixture asserts instruction counts, final context,
and zero backend compilation. Each measurement command is limited to 180 seconds.

```sh
cargo --offline nextest run --release -p x86jit-core --lib \
  -E 'test(pe_transition_throughput)' --run-ignored all \
  --test-threads 2 --success-output final
```

| Policy | Median PE transitions/s | Relifts per sample | Blocks retained |
|---|---:|---:|---:|
| Original epoch flushing | 1,281,834 | 600,000 | 0 |
| Full-stamp hash interner trial | 1,205,944 | 0 | 6 |
| Accepted compact stamp table | 1,851,020 | 0 | 6 |

These measurements precede the bounded-retention revision above. The compact
table used full stamp equality and a linear search; the current implementation
uses a full-stamp hash index and a sixteen-context LRU cap. The table therefore
does not establish throughput for the current policy. This microbenchmark
measures warmed engine transitions, not a whole firmware startup or physical CPU
conformance. Samples are sequential before/after measurements on the same host,
not a statistically isolated throughput guarantee. Raw samples, including the
rejected lookup trial, are in
[decision-20-transition-measurements.csv](decision-20-transition-measurements.csv).

## Amendment (context retention and the unpaged identity, 2026-11-27, accepted by the maintainer)

Decider: maintainer (2026-11-27), accepting both items. Item 1 records a change
that landed earlier without an amendment; item 2 lands with xj-to9.56.

1. **Already on main (241c4cba, xj-to9.53).** It raised `MAX_RETAINED_CONTEXTS`
   from 16 to 64, with least-recently-used eviction. This record was not amended
   at the time, so this text closes that gap. A PC-class embedder's
   extended-memory runtime walks through more than 16 distinct stamps on each
   interrupt reflection. The code, data and stack selectors vary, there is a
   real-mode round trip, and IDTR switches to and from the real-mode IVT. With
   16 retained contexts, every reflection minted new context ids. The runtime's
   own blocks were then relifted under new keys, and their proofs flooded the
   proof map. The interrupted program's hot proofs were evicted under unchanged
   keys. With 64 contexts, that embedder's in-game renderer went from 11.8-13.4
   to 20.9-22.1 M steps/s, 126-134 % of its guest clock.

2. **Unpaged identity (xj-to9.56).**
   - **Identity.** An unpaged Flat32 or Segmented context identity names only
     what its lift reads: the model, CR0.PE and CR0.AM, the CPL, A20, the
     reset-fetch and NEC state, and, for Segmented, the descriptor caches. It
     no longer names the selectors, GDTR, IDTR, LDTR, TR, CR3, IOPL, NT, or
     the G and A bits of the flat caches.
   - **Why the reduced identity is exact.** The lifter is a pure function of the
     code bytes, the IP, the MachineContext, the profile and the alignment mask;
     it receives no CpuState. IOPL-sensitive instructions lower to live
     `Privileged` ops. Selector, descriptor-table and task-register reads, and
     segment loads, run in live helpers. Flat32 admission requires a cached
     limit of exactly 0xFFFFFFFF with base 0, so a G=0 cache cannot be admitted
     as flat. Paged contexts, V86 and the Checked class keep the complete stamp,
     as do the retry, REP and validation paths.
   - **Retention.** 256 contexts are retained. Context ids are never reused
     before a translation flush, so evicting a context no longer walks every
     proof.
   - **Proof map.** The Flat32 and Segmented proof map is bounded by size, not
     only by count.
   - **Measured.** On a local reproduction of the runtime's reflection cycle,
     host instructions per step fall from 2345 to 649, and lifts per million
     steps fall from 31,000-60,000 to 0.
   - **Consequence.** Two unpaged stamps that differ only in fields the lift
     never reads now share one namespace. Every such field stays exact because
     it is read live at execution. A witness lifts IOPL-, selector-,
     descriptor-table- and task-sensitive instructions under one state and runs
     them under another, against the Checked class.

## Amendment: paged proofs survive translation-preserving TLB changes (2026-11-27, accepted)

Accepted by the maintainer on 2026-11-27 for bead xj-to9.70. A protected-mode operating
system ran its paged phases with about one proof lift per five retired instructions: every
TLB generation advance (an INVLPG, the flush it caused to repeat, a fill replacing a fetched
entry) dropped every paged proof, and CR0.TS toggles split the paged stamp. The paged
identity changes as follows; everything else in this record stands.

- The paged proof key and the paged context stamp no longer contain the TLB generation, and
  their CR0 omits MP, EM and TS. ESC and WAIT still test those bits when they execute (SDM
  Vol 3A §2.5 CR0), so no lifted op depends on them.
- A paged proof records the linear and bus address of the first fetched byte of each code
  page it covers. On a hit after a generation advance it translates them again as a fetch
  would; the same bus address keeps the proof, another frame or a fault relifts it
  (`ReliftCause::Translation`). The byte proof against the source is unchanged.
- A TLB flush no longer drops paged proofs (decision-32 Q8, accepted the same day). A guest
  CR3 load, equal values included, a task switch's CR3 load, and a change of A20, CR0.WP,
  CR0.PG or the model still empty the TLB, and they advance the generation, so every proof
  walks its code pages again on its next hit. The proof keys keep naming CR3 through the
  stamp, so each address space keeps its own proofs, and a linear page that another
  directory maps to another frame misses. Only a reset, a mapping change and
  `Vcpu::invalidate_paging` drop every paged proof. The relift diagnostics count guest and
  task CR3 flushes as `TlbAdvance::Cr3Load`, apart from `ExplicitFlush`.
- INVLPG removes only its page's TLB entry, and advances the generation only when a fetch
  had used that entry.
- `Tlb::index` folds the upper page-number bits in shifted left by one, so bit 0 of the
  page number stays unchanged and adjacent pages never share a slot. A block that straddles
  two pages keeps both fetch entries; under the old fold, pages such as 7FFFh and 8000h
  shared a slot, so each hit on such a block walked again.
- The paged proof map is bounded at 4096 blocks or 16 MiB of IR, up from 256 blocks.

## Amendment: reduced identity for paged contexts (2026-11-28, accepted)

Status: **accepted** by the maintainer on 2026-11-28 for bead xj-to9.75. It amends
"Paged contexts, V86 and the Checked class keep the complete stamp" (amendment of
2026-11-27, item 2) for the paged Flat32 class. For every paged class it also changes
how the context table evicts, keys proofs by the frame their code is fetched from
instead of CR3 (replacing "The proof keys keep naming CR3" of the amendment above,
and decision-32 implementation note 13's per-CR3 key), and raises the paged proof
bound.

**Problem.** After the paged proof changes above, a protected-mode operating system's
boot to the desktop still lifted 2.80 M blocks in 266 M retired instructions with
paging on, about 10.5 per 1000. 82 % were First lifts, most of the same flat ring-0
code under a new paged context id with CR3 constant. Two things caused them:

- **Stamp churn.** The OS's 16-bit and V86 transitions reload DS, ES, FS and GS (an
  interrupt from V86 clears all four, SDM Vol 3B §23.3.1.1 step 3). The complete
  stamp names every selector and cache, so the same code ran under many stamps. The
  measured contexts were created by changes to CS, DS, ES, FS, GS, SS, CPL and
  EFLAGS.
- **Fresh ids after eviction.** The stamps outran the 64 retained paged identities.
  An evicted identity lost its proofs, and when the equal stamp came back it got a
  fresh id, since ids were never reused. Its code was lifted again under new keys.
  After the table began evicting one identity at a time (09857cc0), that embedder saw
  1.34 M distinct keys over 64 K addresses, and its context ids grew without bound.

With rules 1 to 3 below, that boot's First lifts fell from 2.31 M to 0.61 M and its
distinct keys to 42 K, but Bound lifts rose from 0.48 M to 1.93 M: proofs no longer
left with every context change, and the working set outgrew the 4096-block bound.
Rules 4 and 5 address that:

- **Per-CR3 keys.** The key named CR3, so a kernel entered from several processes
  needed one proof per block and address space.
- **The bound.** A loop over more blocks than the bound relifts about a quarter of
  them on every pass; the sweep keeps a stable three quarters.

**Rule.**

1. **Paged Flat32 identity.** A paged Flat32 context identity is the reduced identity
   the unpaged path already uses (item 2 above), with CR0.PG added to the CR0 bits it
   names. It names:
   - the model;
   - CR0.PE, CR0.AM and CR0.PG;
   - the CPL;
   - A20, the reset-fetch state and the NEC state;
   - the D/B bits of CS, DS, ES and SS;
   - the class.

   It does not name the selectors, GDTR, IDTR, LDTR, TR, CR3, IOPL, NT, the other CR0
   bits, the FS and GS caches, or the G and A bits of the flat caches. Both the
   dispatcher's identity (`Execution`) and the paged proofs' identity
   (`paging::State`) use it. The paged proof key names CR0 less MP, EM and TS, and
   the frame (rule 4).
2. **Paged Flat32 ids are not interned.** The paged proofs' id of a Flat32 identity is the identity
   itself, packed into one word (`LegacyContextStamp::reduced_word`, bit 63 set). An
   equal state always gives the same key, and these identities never take a slot in
   the context table.
3. **Eviction keeps ids and proofs.** Paged Segmented, Checked and V86 contexts keep
   the complete stamp and the 64-entry table. When a full table evicts its least
   recently used stamp, the stamp's id is kept in a retired map of up to 4096 stamps,
   and its proofs stay in the proof map. When that stamp returns, it takes the same
   id back and finds its proofs. Proofs leave only through the proof map's bound, its
   SMC and translation checks, or when the retired map is full. Then the map forgets
   its least recently used stamp, and only that stamp's proofs leave with it
   (`ReliftCause::ContextEvicted`), one stamp per eviction, so a guest with many
   address spaces sees no cliff. An id still names exactly one stamp until an
   invalidation. The table and the retired map hold at most 4,160 stamps of about
   200 bytes, about 0.9 MB per vCPU, beside the proof map's 32 MiB of IR.
4. **Frame keys.** A paged proof key names the bus address the block's first byte
   translates to, in place of CR3. The resolver translates it on every lookup: a TLB
   entry that permits the fetch, or else the walk the fetch would make (which sets
   A bits and fills the TLB); a walk that faults goes to the lift, which takes the
   fault. A kernel that every directory maps to the same frames has one proof per
   block. A linear address that another directory maps elsewhere is another key, and
   each proof still translates its code pages again after every TLB generation
   advance (CR3 loads included). A page remapped to another frame gets a new proof
   under the new frame's key; the old frame's proof stays, its bytes still guarded
   there, until a write to that frame or the bound drops it, and serves again if the
   mapping returns. Complete stamps (Segmented, Checked, V86) still name CR3, so their
   identities stay per address space. One case costs more than with CR3 keys: a block
   whose first instruction crosses into the next page (the only instruction a paged
   lift lets cross), where every directory maps the first page alike but each maps the
   second to its own frame, has one key for all of them. After each process switch
   its code pages translate again, the second no longer matches, and the block
   relifts; CR3 keys kept one proof per directory. That is correct, only slower.
5. **The bound.** The paged proof map holds 16384 blocks or 32 MiB of IR and
   instruction tables, up from 4096 or 16 MiB: the unpaged map's 8192 blocks with
   room for a kernel's 16-bit and V86 paths, and its byte budget. Measured paged
   blocks of 3 to 10 instructions weigh 1.1 to 1.3 KiB, so the count binds first
   (about 21 MiB at 16384). 1000 blocks of 32 instructions reach the bytes. The
   budget counts IR and instruction tables only (`flat32::weight`), not each proof's
   map entry, page list, `CodeRegistration` or source-index entries, so real use is
   above those figures. The unpaged map's 32 MiB is per vCPU as well: a vCPU that
   fills both reaches about 64 MiB of counted bytes, plus that overhead.

   *Amended 2026-12-01 (accepted by the maintainer):* the paged map keeps the 32 MiB bound
   of IR and instruction tables per vCPU; a block count is only a far safety limit.
   Eviction takes a deterministic pseudo-random victim, hot blocks of the current run
   excepted. (A 64 MiB bound was measured first: it raised peak memory by about 100 MiB
   in an embedder's boot for about 1 % more speed.)

**Why it is as sound as the unpaged reduction.**

- **The lift reads nothing more.** A paged lift reads the same inputs as an unpaged
  one: the code bytes, the IP, the `MachineContext`, the model profile and CR0.AM.
  The only addition is the page walk of its fetch.
- **The fetch is covered without the identity.** The key names the frame the first
  byte translates to under the live CR3 and the CR0 bits that matter, including PG and
  WP. The CPL, which the U/S check of each fetch reads, is in the identity. A proof
  translates its code pages again after any TLB generation advance, so a remap, a
  CR3 load or a downgraded PTE never runs stale code, and a proof found by frame holds
  bytes the source registration guards at that frame.
- **Live reads.** IOPL-sensitive instructions, selector and descriptor-table reads,
  segment loads, task and I/O-permission checks, and CR0.TS for ESC and WAIT run in
  live helpers, as in the unpaged case.
- **FS and GS.** Flat32 IR reaches FS and GS only through checked `Address` ops of
  their live caches.
- **The flat proof.** The class is part of the identity and the key, and is derived
  from the live caches on every reselection. A DS, ES or SS cache that is not flat
  makes the state Segmented, and the Segmented identity names every cache. Within a
  block, an ordinary walk continues past a data-segment load only while the reloaded
  DS or ES is still flat (`reload_continues`).
- **The packed word.** It encodes every field of the reduced identity losslessly
  except the model's semantics id. Every paged proof key names that id, and a model
  change drops every paged proof and link.
- **Kept proofs.** A proof kept for an evicted stamp is valid for that stamp, the
  only stamp its id can name. Its bytes are still guarded by its registration, and
  its pages are revalidated after each TLB generation advance.

**Why paged Segmented keeps the complete stamp.** It could take the reduced identity
by the same argument: the identity would name all six caches, as the unpaged one
does. Complete paged identities, however, carry the derived `MachineContext` and the
dispatcher's identity id (`Execution::reselect_recent`, `paging_selection`,
xj-to9.59). Reducing Segmented was measured to lose those fast paths: the machine32_loops
`farcall`, `segmix` and `farseg` cells on `machine-paged16` and `machine-paged32seg`,
with and without CPL 3, went +8.0 to +13.4 % in host instructions per step. Caching
the context for a reduced Segmented identity would be a follow-up. Item 3 covers its
eviction churn.

**Measured** on `machine32_paged_churn` (release, AArch64 Darwin). The reproduction has
these variants:

- `paged-churn` is the loop as it was.
- `rotate` reloads DS, ES, FS and GS from a 32-entry table at the top of each
  iteration. The table holds flat aliases, byte-granular data segments and null
  selectors.
- `rotate128` uses 128 entries, five of every eight with a non-flat ES. Its
  Segmented phases cycle through about 240 complete stamps.
- `wide:B:K` runs B flat ring-0 blocks, then loads CR3 from K directories that all
  map them to the same frames.

Rules 1 to 3 against 55566a71. Lifts in 20,000 iterations (test-hooks); every lift
was a First lift, and none was a Bound lift, before or after:

| Variant | Lifts before | Lifts after | Distinct keys before | Distinct keys after |
|---|---:|---:|---:|---:|
| `paged-churn` | 42 | 42 | 42 | 42 |
| `rotate` | 544,653 | 277 | ≥ 116,573 (capped) | 277 |
| `rotate128` | 488,912 | 2,147 | ≥ 116,592 (capped) | 2,147 |

The diagnostics cap a site's key set at 4096, so both counts before are lower bounds.
Host instructions per retired step (50,000 iterations, median of 3):

| Variant | Before | After |
|---|---:|---:|
| `paged-churn` | 4,043 | 4,011 |
| `rotate` | 37,272 | 3,799 |
| `rotate128` | 43,489 | 3,915 |

Rules 4 and 5 against rules 1 to 3 alone. Lifts in 200 iterations (test-hooks), and
host instructions per retired step (median of 3):

| Variant | First + Bound before | First + Bound after | Before | After |
|---|---:|---:|---:|---:|
| `wide:1024:8` | 8,273 + 124,133 | 1,035 + 0 | 57,436 | 901 |
| `wide:3000:4` | 12,089 + 438,825 | 3,023 + 0 | 43,721 | 893 |
| `wide:6000:1` | 6,048 + 592,025 | 6,048 + 0 | 29,833 | 892 |
| `wide:12000:1` | 12,091 + 1,794,582 | 12,091 + 0 | 35,257 | 891 |

The `paged-churn`, `rotate` and `rotate128` lifts are unchanged by rules 4 and 5, and
their host instructions per step fall from 4,013 / 3,802 / 3,919 to 3,947 / 3,741 /
3,842: the translation each lookup now makes costs less than it saves. The 12,091
proofs of `wide:12000:1` hold 13.4 MB.

machine32_loops paged cells (49 cells: the interpreted paged paths, the compiled
`machine-paged32-bg` and `machine-paged32-cpl3-bg`, and `cr3switch`; 1 M iterations,
median of 3). Rules 1 to 3 against 55566a71 moved them by −2.7 % (`farcall`, compiled)
to +0.22 % (`farseg` on paged V86) in host instructions per step. Rules 4 and 5 moved
them by −1.3 % (compiled `cr3switch`) to +0.85 % (compiled `farcall` at CPL 3). The
compiled register, memory and callret cells are unchanged at 19.8 / 35.4 / 65.6 (CPL 0)
and 19.8 / 35.2 / 65.4 (CPL 3).

**Consequence.** Two paged Flat32 states that differ only in fields the lift never
reads share one namespace, across address spaces too, and their proofs are shared by
every address space that maps the code to the same frame. A complete stamp evicted
from the table keeps its id, so equal stamps
never fork keys, and the proof bound counts only proofs that some stamp can still
reach. Witnesses:

- `a_paged_identity_names_only_what_its_lift_reads` (core) checks which edits share
  the identity, which share it but rekey the proof (a directory mapping the code to
  another frame, WP), and which split it (AM, A20, CPL, CS.D, class). A directory
  mapping it to the same frame shares both. Segmented and Checked stay complete.
- `a_paged_reduced_identity_reuses_its_proofs_exactly` runs the unpaged reuse cases
  under paging against a fresh vCPU.
- `a_paged_flat32_proof_checks_the_segments_it_reads` covers FS and GS overrides that
  keep their proof through base, limit and null changes. Cases where DS, ES or SS
  becomes non-flat relift, and #GP(0) and #SS(0) are raised on changed limits.
- `paged_context_table_evicts_the_least_recent_identity_and_keeps_its_proofs`
  checks that an evicted stamp returns to its id and proofs without lifting.
- `retired_stamps_leave_one_at_a_time_with_their_proofs` (core) and
  `paged_context_capacity_is_bounded_without_expiring_translations` push more than
  4,160 stamps through: both maps and the proof map stay bounded, every resident proof
  names a held stamp, a retired stamp returns without a lift, and a forgotten one lifts
  again.
- `a_paged_loop_that_reloads_its_data_segments_keeps_its_flat_proofs` runs both
  rotating variants and checks that distinct keys equal lifts.
- `a_kernel_under_many_address_spaces_lifts_each_block_once` runs 512 blocks under 8
  directories and 5000 blocks under one: each block is lifted once and none by the
  bound.

## Amendment: multi-instruction blocks for unpaged Checked states (2026-11-29, accepted)

Status: **accepted** by the maintainer on 2026-11-29 for bead xj-to9.103 (decision-34 Q8). It amends, for unpaged Checked states, item 2 of the amendment of 2026-11-27 ("Paged
contexts, V86 and the Checked class keep the complete stamp") and the one-instruction
Checked blocks of the Decision above. Paged states, Direct, Flat32 and Segmented are
unchanged.

**Problem.** The J5-0 census of an embedder's protected-mode operating system boot found
big real mode (the Checked class, unpaged) at 42.5 % of the interpreted segment-class
retired instructions (88.6 M), almost all of them one-instruction turns, and 4,038 Checked
lifts per million steps. The hot code is a firmware timer read of about 25 instructions
(an OUT to port 43h, two INs from port 40h, ES loaded twice from CX, RETD), called from a
udelay-style busy wait (CALL, SUB, TEST, SETG, RET, TEST, JNE, PAUSE, JMP). Each of its
instructions was a turn: the Checked class lifted one instruction per block, and IN and
OUT end a block. Unpaged V86 has the same shape.

**Rule.**

1. **Identity.** An unpaged Checked context identity (CR0.PG clear: big real mode, the
   reset fetch, other real-mode states outside Direct, protected states outside Segmented,
   and unpaged V86) is a reduced identity. It names:
   - the model;
   - CR0.PE, CR0.AM and CR0.PG;
   - the CPL;
   - A20, the reset-fetch state and the NEC state;
   - EFLAGS.VM;
   - the whole CS cache (base, limit, attributes and the engine markers);
   - SS.B;
   - the class.

   It does not name the selectors, the DS, ES, FS and GS caches, the rest of the SS cache,
   GDTR, IDTR, LDTR, TR, CR3, IOPL, NT or the other CR0 and EFLAGS bits
   (`LegacyContextStamp::reduced`, `CHECKED_IDENTITY_FLAGS`). Paged Checked and paged V86
   states keep the complete stamp, and so does a Direct state whose one-instruction blocks
   the dispatcher resolves through the Checked class (a page that self-modifying code
   rewrites, `direct_shaped`).
2. **Blocks.** An ordinary turn of such a state resolves through the unpaged proof map,
   with the lift Segmented uses (`flat32::lift`): up to 32 instructions inside one linear
   page, ending after an instruction whose flow is not sequential. An instruction that is
   not ordinary (rule 3) is a block of its own.
   Each proof is registered on its physical sources as Flat32 and Segmented proofs are,
   and shares their bound (8192 proofs or 32 MiB). An instruction retry, a task
   continuation and a Direct page that self-modifying code rewrites keep the
   one-instruction Checked blocks, checked against their bytes at every entry
   (`Execution::resolve`, `checked_turn`). The resolver reaches the multi-instruction
   path out of line, and only under an unpaged Checked identity (`checked_reduced`, which
   `sync_class` keeps), so Direct, Flat32 and Segmented turns run none of it; an
   ordinary V86 block takes the `Direct` walk, whose pass applies the V86 segment rules
   by the block's regime (`execute_instructions_from`).
3. **Ordinary instructions** (`interp::legacy::checked_ordinary`) are those of the
   Flat32 and Segmented walk (`flat32_ordinary`), and IN and OUT with the I/O permission
   test of the protected and V86 regimes. A block therefore ends at a far transfer, an
   interrupt, IRET, a CS or SS load, a control-register or descriptor-table write, a
   string instruction, an IOPL-tested instruction of the protected and V86 regimes, a
   mode change, and wherever a Flat32 or Segmented block ends.
4. **Data-segment loads.** A DS, ES, FS or GS load never ends the block, whatever value it
   loads (`reload_continues`): every later operand of the block, of the reloaded segment
   or another, is a live check of the live cache. `MOV ES,CX` with the value ES already
   holds leaves the state unchanged. With another value the identity is still unchanged,
   since it does not name ES, but the class can change: real mode becomes Direct when the
   reload makes every cache match its selector, and a protected state can become
   Segmented. The dispatcher therefore derives the context again where a block that
   reloaded a segment ends, and after a handoff in a Checked walk it always derives it
   again instead of comparing the identity (`reselect_after_handoff`).
5. **Port I/O inside the block.** An IN or OUT of an ordinary unpaged Checked walk
   that a device serves in process completes inside the walk (`BlockPass::port`,
   `vm::device::in_pass_port`) when all of these hold:
   - it is neither the walk's last instruction nor its last step;
   - the run's in-block hook is armed for this walk (`InBlock::arm`: no transfer, retry,
     event continuation or A20 change open);
   - the handler returns Handled with no effect (`Effects::none`).

   The request carries the positions the handoff reports: the IN or OUT retires at its
   exit, so the request counts it, and its unit starts before it. Its IP is the IN's or
   OUT's own, and its CS is the walk's. An IN's answer goes to AL, AX or EAX as
   `Vcpu::complete_port_in` writes it, and the walk goes on at the next instruction.
   Otherwise the exit stands, and a result the handler already gave is kept for the
   handoff (`Run::decided`), so the handler is called once per transfer. A handoff from
   the middle of a block names its own IN or OUT (`checked_port_ip`). A vCPU whose
   Checked walk handed off such a port asks for the hook from its next run on
   (`device::Cpu::checked_ports`), as compiled ports do (`Compiling::ports_wanted`), for
   the runs that start in an unpaged Checked context: a paged operating system that
   runs long after the firmware creates no hook for it.

**Why it is exact.**

- **The lift reads nothing more.** A lift is a pure function of the code bytes, the IP,
  the `MachineContext`, the model profile and CR0.AM, and its fetch reads the CS cache
  and A20 through the model's bus mask. The context is derived from the model, CR0.PE and
  PG, EFLAGS.VM, the CPL, the reset fetch, CS.D, SS.B and the class, all named here.
  `specialize_segments` bakes caches only into Segmented IR: every Checked data and stack
  operand is a live `Address` check (`legacy::access`, or `legacy::virtual8086_access` in
  V86), which reads the live cache.
- **Live reads.** Selectors (`ReadSelector`), descriptor-table reads and writes, segment
  loads, the I/O permission bitmap through TR (`privilege::check`; SDM Vol 1 §20.5.2
  pp. 20-4–5; 80386 PRM §8.3.2 pp. 8-5–6), the IOPL tests, CR3 and CR0.TS run in live
  helpers, as in the unpaged reduction of 2026-11-27.
- **The class** is part of the identity and is derived from the live state at every
  reselection (rule 4).
- **Code writes.** A proof's bytes are guarded by its source registration. A store into a
  registered page sets the dispatch word, which the walk polls at every instruction
  boundary, so no stale successor runs. The one-instruction blocks compared their bytes
  at each entry instead.
- **Faults and MMIO retries.** Each instruction of the walk keeps its own commit point,
  as in Flat32 and Segmented blocks. An MMIO handoff from inside a multi-instruction
  Checked block retries a one-instruction slice of it, as Segmented blocks do.
- **In-block ports.** The transfer is its instruction's last effect: the I/O permission
  test runs before it, and RIP is already past the instruction. A served callback with no
  effect changes nothing a later instruction or the dispatcher between turns reads: no
  RAM, INTR level, NMI, host stop, A20, paging request or deadline. The walk's step cap,
  computed from the deadline and the INTR state, still holds. A trap flag, a shadow or an
  open delivery makes the turn one step, where the walk's last step keeps the handoff.

**Measured.** `x86jit-bench/examples/machine_checked_timer.rs` reproduces the hot loop.
The timer routine reads a PIT-like counter, served in process, from the busy wait, in big
real mode and in unpaged V86 (IOPL 0, the TSS bitmap permitting the ports). Each sample
is 2 M steps after a warm-up of 200,000, release, AArch64 Darwin, median of 3. Turns
per retired instruction are the dispatcher's block count (`test-hooks`):

| Path | Model | Turns per instruction, before / after | Host instructions per step, before / after |
|---|---|---:|---:|
| big real | 80386 | 1.000 / 0.210 | 2,201 / 797 |
| big real | i486DX | 1.000 / 0.210 | 2,201 / 797 |
| unpaged V86 | 80386 | 1.000 / 0.210 | 2,275 / 818 |
| unpaged V86 | i486DX | 1.000 / 0.210 | 2,276 / 818 |

The routine's three port transfers per call (0.092 per retired instruction) are still each
one handler call. The warm loop lifts nothing either way.

Cells this change should not move, `real16_loops` against c560a856 (all 16 workloads ×
9 paths, 2 processes of 3 rounds per side, release and `perf` profile): every `legacy-*`
cell is within ±0.3 % in `perf` (the largest `smc-next-1` and `smc-next-64` on the 286
and 386, +0.11 to +0.14 %) and in release. Single processes of the SMC workloads of the
twenty-bit paths vary by about ±1.3 % between runs on both sides (`smc-rmw-64`); measured
again on its own, `smc-rmw-64` on `machine-i8086` is +0.05 % (release). `machine32_loops`
(1 M iterations, against 75de2d45): `machine-real16` and `machine-paged-v86` within
±0.2 % (release).

The first landing candidate missed the CI two-profile gate on Linux arm64 (`smc-next-64`
on the 286 and 386, +0.7 % release and +0.6 % `perf`; `call-ret` +1.1 % `perf`). The
causes, found by reverting one part at a time on `perf`:
- a sixth `BlockWalk` variant for V86 blocks (+1.0 % on `call-ret` and
  `ip-boundary-64`), now the `Direct` walk with the regime test in its pass;
- a class test in the dispatcher's turn (+0.33 % on `smc-next-64`), now one flag test in
  `Execution::resolve`.

The hook rule 5 asks for is created only for runs that start in an unpaged Checked
context. `machine_checked_timer paged-after` warms the big-real loop and then runs a paged
Flat32 register loop on the same vCPU in calls of 64 steps, with the port handler
attached. It costs 721.8 host instructions per step at c560a856, 727.5 when every later
run created the hook, and 725.3 with this rule (release, 80386 and i486DX alike).

**Consequence.** States that differ only in fields a Checked lift never reads share a
namespace. Examples are a firmware routine that reloads ES, a real-mode interrupt
vector table moved through IDTR, and a V86 monitor that edits TR. Checked turns of ordinary
code run several instructions, and served ports no longer end them. Retained Checked
proofs count against the unpaged proof map's bound, beside Flat32 and Segmented ones.

**Witnesses.**

- `legacy_checked_blocks::checked_timer_loop_matches_the_one_instruction_lift` and
  `checked_device_outcomes_match_the_one_instruction_lift` (386 and 486, big real and
  unpaged V86) run each program on two machines, the one-instruction blocks with every
  port handed off (`Vm::set_checked_blocks_for_test(false)`) against the blocks. The
  budgets are 1, 2, 3, 7, 13, 64, 997 and 100,000 steps, and mixed schedules. After every
  call they compare the step result, the steps, the registers, the retired count, the
  RAM and the device transcript (every request with its positions, unit start, IP and CS).
  The device outcomes are served, Fallback, DeviceFault, a RAM write, a code write into
  the running block and INTR changes; MMIO reads and writes, rotating ES values, a store
  into a later immediate of the same block, STI/CLI windows, an INT 21h and IRET round
  trip and an IN the V86 bitmap denies run between the ports. The device outcomes also
  run in V86 at IOPL 0, where STI, CLI and INT 21h are #GP after earlier instructions of
  their block committed. At 100,000 steps the timer loop takes less than a third of the
  reference's turns.
- Three more programs lockstep the same way:
  - `checked_firmware_mode_switches_and_device_effects_match_the_one_instruction_lift`
    (386 and 486, big real). Each iteration enters unreal mode: CR0.PE set, a far JMP,
    an FS load, PE cleared, a far JMP back. It then runs SMSW and LMSW, an INT 21h round
    trip, the PIT-like ports, and a port whose handler changes A20 and sets a deadline.
    Another port raises NMI and asks the host to stop. A load through FS above 1 MiB
    reads what A20 selects.
  - `checked_loadall_style_80286_state_matches_the_one_instruction_lift`: an 80286 in
    real mode whose DS cache base is not its selector times 16.
  - `checked_protected_state_above_iopl_matches_the_one_instruction_lift` (386 and 486):
    16-bit protected code at CPL 3 and IOPL 0, Checked by a not-present GS cache. It has
    ports the TSS bitmap permits, ES and FS loaded from the GDT inside a block, MMIO, and
    a denied IN, CLI and INT 21h, each #GP after committed instructions of its block.
- `a_checked_identity_reuses_its_proofs_exactly` lifts under one state and runs under
  another, against a vCPU that only ran the second. Data caches and selectors, IDTR for a
  real-mode INT, SIDT and SGDT, the V86 bitmap through TR, IOPL for a V86 CLI, and a V86
  ES reload reuse the proof. A20, SS.B and CS.D lift again.
- The decision-20 witnesses of the one-instruction Checked blocks run that walk through
  the test-only switch. Their identity expectations follow rule 1: LDTR, TR and the CS
  selector no longer separate unpaged Checked namespaces, and the PE transition loop
  retains two identities, not four. The unpaged-block-pass census
  (`in_pass_census_equals_exit_and_stage_two`) completes MMIO transfers in unpaged V86
  blocks too. `legacy_smc_selective` counts its real-mode loop, which is a Checked state,
  as the multi-instruction proofs it now lifts.

## Amendment: live-segment identity for paged Segmented and V86 proofs (2026-11-29, accepted)

Status: **accepted** by the maintainer on 2026-11-29 for bead xj-to9.104 (decision-34 Q12). It amends, for the paged
proofs' identity (`paging::State`), rule 3 of the amendment of 2026-11-28 ("Paged
Segmented, Checked and V86 contexts keep the complete stamp"), the sentence of its
rule 4 "Complete stamps (Segmented, Checked, V86) still name CR3", and its section "Why
paged Segmented keeps the complete stamp". The dispatcher's identity (`Execution`) of
those states, the unpaged identities, paged Flat32 and the proof key are unchanged.

**Problem.** An embedder's census of a protected-mode operating system boot at 165a2340
counted 3,352 paged Segmented lifts per million steps, the most of any class (paged
Flat32 575, Checked 287), and more data-cache tuples per block start than the census's
1,024 cap at many starts. The complete stamp names every selector and every cache, so
16-bit protected code with many selectors (module calls that reload DS and ES) and V86
code that reloads its paragraphs lifted the same blocks under every DS/ES pair, and
under every CR3. Past the 64 retained and 4,096 retired stamps, each new pair also
forgot an old one with its proofs.

**Rule.**

1. **Identity.** The paged proofs' identity of a paged Segmented or Checked state (V86
   among them) is the *live-segment identity* (`LegacyContextStamp::live_segments`,
   `live_identity`). It names:
   - the model;
   - CR0.PE, CR0.AM and CR0.PG;
   - the CPL;
   - A20, the reset-fetch state and the NEC state;
   - EFLAGS.VM;
   - the whole CS cache;
   - for Segmented the whole SS cache, for Checked and V86 SS.B;
   - the class.

   It does not name the selectors, the DS, ES, FS and GS caches, GDTR, IDTR, LDTR, TR,
   CR3, IOPL, NT or the other CR0 and EFLAGS bits. It is interned in the 64-entry table
   and the retired map of rule 3 of 2026-11-28, as the complete stamps were. The proof
   key still names the frame of the first byte and CR0 less MP, EM and TS.
2. **The dispatcher keeps the complete stamp.** `Execution` still selects the complete
   stamp of these states, with the context it keeps for it (`reselect_recent`). The
   paging state maps the dispatcher's identity id to the live-segment identity, as it
   did to the complete one (`paging_selection`, xj-to9.59): a recent entry records the
   last complete id compared with it, and a hit takes it unread
   (`State::reconcile_reduced`).
3. **The lift bakes only what the identity names.** A paged Segmented lift specializes
   the CS and SS operands (`flat32::specialize_segments`, `State::baked`). Every DS, ES,
   FS and GS operand stays a live `Address` check of the live cache. The paged walks
   check a usable expand-up data segment, readable and for a store writable, with the
   whole operand within the limit, before `legacy::access`
   (`legacy::expand_up_access`), and give `access` every other case.
4. **Test-only reference.** `Vcpu::set_complete_paged_identity_for_test` restores the
   complete stamp and the baked data segments.

**Why it is exact.**

- **The lift reads nothing more.** A paged Segmented or Checked lift is a pure function
  of the code bytes, the IP, the `MachineContext`, the model profile and CR0.AM. Its
  fetch reads the CS cache, the CPL (the U/S check) and A20. The context comes from the
  model, CR0.PE and PG, EFLAGS.VM, the CPL, the class, CS.D and SS.B. The identity
  names all of these. The page walk of the fetch is covered as for paged Flat32: the key
  names the frame and CR0, and the code pages translate again after every TLB generation
  advance.
- **Baked caches are named.** `specialize_segments` folds CS and SS caches into
  `SegmentedAddress` proofs of a Segmented block, and the identity names both caches
  whole. A Checked lift folds none: its operands are `legacy::access` or
  `legacy::virtual8086_access` checks of the live cache.
- **Live reads.** DS, ES, FS and GS operands read the live cache. The other inputs are
  read live by their helpers, as in the unpaged reductions: PUSH and POP read SS, and
  selectors, descriptor-table reads and writes, segment loads, the IOPL tests, the I/O
  permission bitmap through TR, CR3 and CR0.TS each have a helper. IOPL-sensitive
  instructions are blocks of their own in both protected mode and V86.
- **The fast check is the passing case of `access`.** In every mode it answers only
  where `access` passes, with the same linear address (SDM Vol 3A §§3.4.5.1,
  6.3–6.4; 80386 PRM §§6.3.1.1–6.3.1.2). A fetch, a code segment, an expand-down
  segment, an unusable segment and an operand past the limit go to `access`.
- **The class** is derived from the live state at every reselection. A walk that
  reloads a data segment reports a context change, and the dispatcher derives the
  context again from its complete stamp. Under the old identity, a Segmented block
  also continued past a reload (`reload_continues`), with its later operands of the
  reloaded segment live.
- **The shortcut.** The live-segment identity is a function of the complete stamp, the
  class included, because `derive_context` reads only stamped fields. An id names one
  complete stamp until a translation flush, which clears the recorded ids
  (`forget_dispatch_ids`).

**Measured.** `machine32_paged_churn seg16:T` and `v86seg:T` (`paged_churn::setup_segments`)
run a paged loop of 16-bit code, at CPL 3 and IOPL 0 (Segmented) or in V86 at IOPL 3.
Each iteration loads DS and ES from T pairs at distinct bases (64 DS values, T/64 ES
values) and runs DS, ES and SS operands, a near call with a BP frame and a far call
into a second code segment. Each iteration is 30 instructions. The lift counts come
from 20,000 iterations with `test-hooks`. Host instructions per step come from 100,000
iterations, release, AArch64 Darwin, median of 3 rounds.

| Variant | Lifts per million steps, before / after | Host instructions per step, before / after |
|---|---:|---:|
| `seg16:256` | 2,568 / 18 | 2,410.7 / 1,960.9 |
| `v86seg:256` | 2,567 / 17 | 2,147.7 / 1,696.0 |
| `seg16:4096` | 200,003 / 18 | 13,862.0 / 1,991.9 |
| `v86seg:4096` | 200,003 / 17 | 13,549.5 / 1,725.9 |
| `rotate128` | 985 / 35 | 2,157.8 / 2,086.8 |
| `os16` | 19 / 19 | 2,407.0 / 2,372.0 |

The remaining lifts are the warm-up's. The steady loop lifts nothing. What is left of
the host cost is the dispatcher's complete identity of each new pair: 256 retained
stamps, LRU eviction and a fresh id, which a follow-up can reduce.

`machine32_loops` (1 M iterations, median of 3, against 165a2340), host instructions per
step:

- **Unchanged within ±0.2 %.** `segmix`, `farcall` and `farseg` on `machine-paged16`,
  `machine-paged16-cpl3`, `machine-paged-v86`, `machine-paged32seg` and
  `machine-paged32seg-cpl3` moved between −0.18 % and +0.00 %. Every
  `machine-paged-v86` cell moved between −0.08 % and +0.19 %.
- **`callret` on the paged Segmented paths:** +0.19 to +0.21 %.
- **`register` on every paged path, Flat32 and V86 included:** +0.15 to +0.25 %. The
  change does not touch the code this loop runs, so this is layout. Removing the walk's
  fast check left it as it was.
- **`memory` on the paged Segmented paths:** +1.15 %. This loop runs two DS operands in
  five instructions, and each is now a live check, about 21 host instructions more than a
  baked proof. Without the fast check it was +3.0 %.

An earlier candidate that baked only CS cost +0.77 % on `callret`, because its SS
operands were live. Naming SS for Segmented removed that cost. SS changes with the task
or the ring, so SS does not fork identities per call.

The `real16_loops` campaign compared the working tree against 165a2340, with all 16
workloads × 9 paths, 3 processes per cell, in the release and `perf` profiles. It passes.
Every `legacy-*` cell is within ±0.17 % (the largest are `smc-next-64` and
`smc-next-1` on the 286 in release, +0.12 to +0.16 %). The one cell above +0.3 % is
`smc-rmw-64` on the four twenty-bit paths. It was +0.32 to +0.35 % in both profiles in
the first campaign. A second campaign, after the review fixes, measured +0.31 to +0.32 %
in `perf` and +0.02 to +0.04 % in release. The change does not touch that path: it gives no new code to the twenty-bit, Direct or
unpaged dispatch. Every path mean is within ±0.02 %, and the store probe is within
±0.012 %.

**Consequence.** Paged 16-bit protected code and V86 code keep one proof namespace per
code and stack segment, whatever their data segments, selectors, descriptor tables and
CR3, and the frame key shares their proofs across address spaces, as paged Flat32's
are. The cost is that data operands of paged Segmented blocks are checked live (rule 3).
Compiled Machine blocks for these classes (decision-34) read every data and stack
segment live and name only CS in their key (decision-34 Q1). Paged Segmented IR still
carries a baked SS proof (`SegmentedAddress`) that `MachineBlockKey` does not name.
Only the interpreter's identity, which names the whole SS cache, guards that proof, and
a compiled unit is shared across SS values. J5a must therefore read SS live and must
not rely on the baked SS proof. Its lowering must also accept live `Address` operands
of DS, ES, FS and GS in Segmented IR.

**Witnesses.**

- `legacy_paged_segment_identity::paged_segment_reload_loops_match_the_complete_identity`
  and `paged_segment_faults_after_reloads_match_the_complete_identity` (386 and 486) run
  each program on two machines: the live-segment identity against the complete stamp
  with baked segments (rule 4). The step budgets per call are 1, 2, 3, 7, 13, 64, 997,
  5, 4096 and 100,000, in turn. After every call the witnesses compare the step result,
  the registers, the retired count and all RAM.
  - The reload loops are `seg16:256` and `v86seg:256`. The live-segment identity lifts
    less than a twentieth of the reference's blocks.
  - The fault program (`paged_churn::setup_segment_faults`) reloads DS, ES and at CPL 3
    SS from 64 sets. It has DS limits of 7Fh, FFFFFh and 1FFFFh, expand-down DS limits
    of 1Fh and 8Fh with B clear and 1Fh with B set, a null DS used after its load, ES
    limits of 20h, expand-down ES with B clear and set, and read-only ES under a
    read-modify-write. A word at offset FFFFh runs through DS and ES: it is past a
    64 KiB bound and an expand-down segment's bound with B clear, and within one with B
    set. A 67h 32-bit offset of 12340h runs in the 16-bit code. SS has a 7FFFh limit and expand-down limits at the stack pointer,
    with B clear and set, under PUSH, POP, CALL and the far routine's frame. CLI at CPL
    3 and IOPL 0 is #GP. In V86 at IOPL 0, CLI, PUSHF, INT 21h, a word at offset FFFFh
    and the 67h offset are each #GP. Ring-0 handlers count the faults and skip the faulting instruction.
  - Making the lift bake DS and ES under the live-segment identity fails all three
    witnesses.
- `a_paged_segmented_proof_checks_the_segments_it_reads` runs state B on state A's proof.
  - These B states reuse the proof: a moved DS or ES base, a DS limit and an expand-down
    DS (#GP), an ES limit and a read-only ES under STOSD (#GP), and a null FS (#GP).
  - These B states lift again: an SS base, an SS limit, an expand-down SS (#SS), a CS
    limit, and SS.B.
- `a_paged_reduced_identity_reuses_its_proofs_exactly` now runs paged Segmented too.
- `a_paged_identity_names_only_what_its_lift_reads` (core) checks which edits share the
  live-segment identity. The test-only reference splits on every field.
- `expand_up_access_is_the_passing_case_of_access` (core) compares the fast check with
  `access` over types, B, limits, offsets, widths and access kinds, in real and
  protected mode on the 80286 and the 80386.
- The context-table witnesses (`paged_context_table_evicts_the_least_recent_identity_and_keeps_its_proofs`,
  `paged_context_capacity_is_bounded_without_expiring_translations`,
  `retired_stamps_leave_one_at_a_time_with_their_proofs`) make their stamps from the CS
  limit, which the identity still names. `a_returning_segmented_stamp_keeps_its_proofs`
  now lifts its Segmented blocks once, not once per ES segment.
  `tlb_context_edits_keep_stale_translations_and_reuse_prior_blocks` keeps its proof
  through a DS limit, DS selector or IOPL edit, and splits it on a CPL or CS limit edit.

## Amendment (2026-12-01, accepted by the maintainer)

Paged Execution may use the live-segment identity. The class is rederived after reloads, reselection is skipped only when class and identity match, and retry/event stamps stay complete.
