---
id: decision-38
title: Segmented compiled flag singletons
date: '2026-12-03 20:55'
status: accepted
---
Proposed 2026-12-03; accepted by the maintainer 2026-12-03.

## Context

Decision-34 §2 leaves Segmented flag instructions interpreted. Landing A of
xj-to9.132 extends only that admission, preserving decisions 29 and 30's
exact accounting and commit-last rule.

## Proposal

Admit PUSHF/POPF (16 or 32 bits), CLI and STI as single-instruction protected
Segmented units on the 386/486, CPL 0 or 3, paged or unpaged. Use the existing
flag-image and privilege helpers and boundary result. Stack transfers check
live SS rights and limits before committing SP; CPL-3 alignment checks defer.
Denied privilege stays interpreted or defers before committing. Paged lifts
requested for compilation isolate these flag instructions with the existing
singleton splitter; interpreter-only block shapes stay unchanged. Ordinary-op
lowering and its default-outcome rule remain unchanged. No new cache, state, clock or boundary ABI is needed.

Sources: SDM Vol 2A §3.3 CLI Table 3-7; Vol 2B §4.3 POPF Table 4-20,
PUSHF, STI Table 4-22. The pinned edition places stack-switch inhibition at
Vol 3A §7.8.3 (the older numbering is §6.8.3). No catalogued model has CR4,
so VME/PVI remains outside this proposal; injected VIF/VIP bits confer no
privilege and retain the reference interpreter's model-specific treatment.

## Consequences

Direct and SS-load compilation remain separate landings. An STI that changes
IF returns its existing shadow result to the dispatcher. The instruction under
the shadow remains interpreted. Each landing needs its own optimization row,
witnesses and two-profile measurement; this proposal grants no gate exception.
