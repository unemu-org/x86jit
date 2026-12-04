---
id: decision-40
title: Compiled SS loads
date: '2026-12-04'
status: accepted
---
Proposed 2026-12-04; accepted by the maintainer 2026-12-04.

## Context

Decisions 38 and 39 cover flag singletons only. Landing C of xj-to9.132
compiles SS-load completion and reports its inhibition to the dispatcher,
preserving decisions 29 and 30's exact accounting and commit-last rule.

## Proposal

Admit MOV SS, POP SS and LSS as single-instruction protected Segmented
and real-mode Direct units on the 386/486, CPL 0 or 3, with paging where
Segmented admission supports it. Reuse the protected segment-load helper
and its descriptor checks, or the Direct paragraph reload. Read all operands
and validate the selector before committing SS, SP or the LSS destination.
Cases requiring a descriptor walk, an accessed-bit write, a device or a fault
defer before committing. Existing whole-operand stack/segment checks, alignment
gates and A20 admission remain required.

Return MOV/POP SS inhibition as an additional outcome bit in the existing
whole-unit boundary result. Compare the selector and full SS cache before
and after the load; a changed SS image requests context reselection, including
when its class and B bit stay the same. Inhibition must still reach dispatch
when SS is unchanged.
LSS commits its register pair without arming inhibition, matching the reference
interpreter. No new cache, runtime state, clock or boundary return code is needed.

Sources: SDM Vol 3A §7.8.3 (the pinned edition's numbering) specifies
MOV/POP SS inhibition and explicitly excludes LSS. Vol 3C §27.4.2,
Table 27-3 bit 1, explicitly includes maskable and nonmaskable interrupts.
Vol 2B §4.3 MOV and POP specify selector checks and stack completion;
the pinned edition places LDS/LES/LFS/LGS/LSS in Vol 2A §3.3, pp. 3-540–543. A not-present SS
selector raises #SS; #NP belongs to the data-segment control witness.

## Consequences

The instruction under an STI/SS hold remains interpreted. Compiling it is
landing D and is outside this proposal. Flat32 and Checked keep their
existing admission. This landing needs its own optimization row, reference
interpreter witnesses and two-profile measurement; this proposal grants no
gate exception. Accepted decisions remain unchanged.
