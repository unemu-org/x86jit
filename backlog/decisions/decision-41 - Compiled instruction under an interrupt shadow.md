---
id: decision-41
title: Compiled instruction under an interrupt shadow
date: '2026-12-04'
status: accepted
---
Proposed 2026-12-04; accepted by the maintainer 2026-12-04.

## Context

Decisions 38–40 compile flag and SS-load singletons but leave the instruction
under their inhibition interpreted. Landing D of xj-to9.132 removes that
refusal for admitted Direct and Segmented units, preserving exact accounting
and the dispatcher's event ordering.

## Proposal

Admit existing ordinary Direct and Segmented units and supported flag/SS
singletons while STI or MOV/POP SS inhibition holds. Native units deliver no
asynchronous events internally, and the dispatcher already tests IRQ/NMI
eligibility using the live shadows. Together,
these protect the boundary before the held instruction without fusing it with
the shadowing instruction.

Quiet entries reuse the ordinary whole-unit budget. A pending IRQ, NMI, TF,
device boundary, completion or queued A20 change keeps the one-step cap. Every
unit must fit its existing budget: a singleton can compile at an eventful
boundary; a longer unit retains the budget fallback. No instruction splitter,
per-instruction native check, cache, runtime state or boundary ABI is added.

A quiet completed prefix consumes incoming inhibition and clears its call-local
one-step boundary term before the existing chain checks or deferred suffix.
The quiet-entry predicate proves that no other one-step term was set. The
ordinary completion fast path therefore stays valid. Eventful entries retain
their one-step epilogue; flag/SS singleton outcomes also keep the incoming
hold until ordinary outcome handling, so consecutive SS loads cannot extend
IRQ inhibition.
Interpreter fallbacks keep their original one-step cap. A defer before native
retirement also walks at most one instruction with the incoming inhibition.
A fault reported before first retirement preserves the reference interpreter's
pre-delivery hold; a later fault cannot revive consumed inhibition. Exception
delivery retains its existing shadow cleanup.

This is the simplest mechanism because the existing unit boundary, dispatcher
checks and whole-unit budget already provide the required protection. Fusing
an SS load with its successor would need new lifting and SS-context rules.
A native budget check before instruction two taxed ordinary loops by up to 6%;
reusing existing units avoids that per-unit cost. This proposal grants no gate
exception.

Sources: SDM Vol 3A §7.8.3 specifies MOV/POP SS suppression through the
following instruction or exception delivery, and only the first consecutive
SS load's
guaranteed suppression. Vol 3C §27.4.2 Table 27-3 bits 0–1 specifies STI
and MOV/POP SS interrupt blocking, including NMIs for SS. Vol 2B §4.3 STI
Table 4-22 inhibits only when IF changes from zero, so a second STI with IF
already set does not extend its hold. Preserve the reference interpreter's
separate NMI policy for consecutive SS loads (spec.md §17.10).

## Consequences

Flat32 and Checked retain their existing admission. Multi-instruction units
still interpret when a forced one-step budget cannot hold them; that is the
existing budget refusal, rather than a shadow-only refusal. REP/string units
retain their existing interpreted element scheduling under a hold. This landing
includes an optimization row, reference-interpreter witnesses and two-profile
measurement. Accepted decisions remain unchanged.
