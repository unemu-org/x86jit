---
id: decision-39
title: Direct compiled flag singletons
date: '2026-12-03'
status: accepted
---
Proposed 2026-12-03; accepted by the maintainer 2026-12-04.

## Context

Decision-34 §2 admits canonical real-mode Direct blocks on the 386/486.
PUSHF/POPF and STI still fall outside that lowering. Decision-38 covers
protected Segmented flag singletons only; landing B of xj-to9.132 extends
the Direct path using landing A's helpers and exact boundary reporting.

## Proposal

Admit PUSHF/POPF (16 or 32 bits), CLI and STI as Direct real-mode
singletons on the 386/486. Preserve the existing Direct resolver and A20
admission. Reuse the flag-image and flag-load helpers; form SS:SP from
the live selector with the existing whole-operand FFFFh gate before any
stack or flag commit. Real mode checks no IOPL. Return an STI's existing
shadow result to the dispatcher. Split prefixes keep their original interpreter
walk, and a failed Shared walk reports its existing STI boundary state back
to the dispatcher. No new cache, state, clock or boundary ABI
is needed. Flat32, Segmented and Checked retain their existing admissions;
big real and V86 are Checked, not Direct.

## Sources

SDM Vol 2A §3.3 CLI Table 3-7; Vol 2B §4.3 POPF Table 4-20
(real-address mode rows, both operand sizes), PUSHF and STI Table 4-22.
SDM Vol 3B §23.1.1 specifies real-mode segment addressing and bounds.
SDM Vol 3A §7.8.1 specifies interrupt inhibition after STI.

## Consequences

The instruction under an STI/SS hold stays interpreted. SS-load completion
and shadow reporting (C), and compilation under a hold (D), remain separate
landings. This landing needs its own optimization row, reference-interpreter
witnesses and two-profile performance measurement, with no gate exception.
No accepted decision text changes.
