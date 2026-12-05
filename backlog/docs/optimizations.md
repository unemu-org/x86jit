# Caches and optimizations of the Machine and legacy dispatch

Every cache or optimization that the Machine and legacy dispatch keeps is a
row of the table below (xj-zw2.10). Beside its type in the source a comment
`// Optimization row: <name>.` names the row, so a reader of either finds the
other. `scripts/tests/test_optimizations.py` parses the table and checks it
against the code; the rule for a new optimization is in
[`conventions.md`](conventions.md) § *Optimization rows*.

File:line references in the descriptive cells are as of commit `0ad5be27`;
the checked cells name identifiers, which do not move with an edit above
them. A cell nobody has established says `UNKNOWN`.

## Columns

| Column | Content | Checked |
|---|---|---|
| Name | unique, as the source marker spells it | the marker exists in the owner file, once |
| Owner | `` `path` `Ident` ``: the file, and the type, field or constant beside which the marker stands | the path exists and `Ident` appears within 12 lines after the marker |
| Assumes | clocks of `vm::invalidation::Clock`, comma-separated, or `none`; then `; ` and the facts that are no clock | every clock is a `Clock` variant; a converted row's clocks equal its `Assumes` impl |
| Provides | what a hit saves | no |
| Advanced or cleared by | what refuses or empties the entries | no |
| Capacity and eviction | the bound and who leaves first | no |
| Off-switch | `` `ident` `` of the switch that turns it off, or `none` | `ident` is defined (`fn`, `static`, `const`, enum) in `x86jit-core/src` |
| Reference mode | `off: <phrase>`, `kept: <phrase>`, `absent` (exists only in compiled runs; the reference interprets) or `not-covered` | `off`/`kept`: the phrase stands in that list of `vm/legacy/reference.rs`; `off` also needs an off-switch |
| Witness | `` `path::fn` `` (a matrix cell: `` `path::module::cell` ``) of a test that reaches the refusal path, or `UNKNOWN` | the test exists |
| Matrix | `Dependent::X` where the dependent is converted (`vm/invalidation.rs`), or `not converted` | the variant exists, has a column in `machine_clocks.rs`, and every variant has a row |
| Measured benefit | the measurement and its commit, or `UNKNOWN` | no |

## Table

| Name | Owner | Assumes | Provides | Advanced or cleared by | Capacity and eviction | Off-switch | Reference mode | Witness | Matrix | Measured benefit |
|---|---|---|---|---|---|---|---|---|---|---|
| paged proof table shrink | `x86jit-core/src/vm/legacy/proof_map.rs` `shrink_table` | none; allocation maintenance holds no guest fact | releases excess retained table backing after paged eviction sweeps | `make_room_paged` shrinks sparse tables after `evict` and refreshes charged bucket counts | retained buckets above twice len, minimum 16; 25% headroom must fit a smaller table; 16-sweep cooldown per table, bypassed when empty; vectors retain capacity | none | not-covered | `x86jit-core/src/vm/legacy/proof_map.rs::tests::paged_table_shrink_has_headroom_and_preserves_registrations` | not converted | xj-to9.160 mechanism 2: peak 818.6 -> 410.1 B/proof; 436.0 after 100K churn inserts; four further compactions across 34 sweeps; all 113 paged cells below baseline; details below |
| proof image slots | `x86jit-core/src/vm/legacy/proof_map.rs` `Images` | Source; validity and lifetime follow the owning proof map | retained lift images indexed by the existing source slot instead of duplicated proof keys | image indices are removed before a source slot is released; clear drops both indices | two hash tables reserved and charged at actual backing capacity; freed with their owning proof map | none | not-covered | `x86jit-core/src/vm/legacy/paging.rs::tests::proof_images_follow_source_slot_reuse` | not converted | xj-to9.160: fresh 43K hash backing 556.4 -> 410.1 B/proof (-6 MiB); retained high-water 1111.2 -> 818.6 (-12 MiB); insert/evict instruction counts improve; 113 final paged cells at most +0.176%; details below |
| paged instruction table suffix | `x86jit-core/src/interp/legacy/paging.rs` `Insn` | none; immutable metadata derived from the owning block | published instruction tables omit entries after the last instruction marker, preserving entry layout and direct op indexing | freed with the owning table | one entry through the last marker; follows its proof and lane slots | none | not-covered | `x86jit-core/src/interp/legacy/paging/tests.rs::published_tables_end_at_the_last_instruction_marker` | not converted | paged game census: mean charged bytes 1289.5 -> 1176.2 (-8.8%); 89 paged perf cells at most +0.180% after the longer borderline-cell run; details below |
| paged proof pages | `x86jit-core/src/vm/legacy/paging.rs` `Proof` | Tlb; bytes and key are the paged proof map's (row proof map) | a paged proof's code pages without a walk while the TLB generation holds (`validated`, vm/legacy/paging.rs:97) | a TLB generation advance revalidates every page (vm/legacy/paging.rs:403); a mapping change drops every proof (`State::reconcile`) | with the paged proof map | `reference_on` | off: proof hits of the paged | `x86jit-tests/tests/legacy/machine_clocks.rs::proof_pages::invlpg` | Dependent::ProofPages | 9b24ef06 (xj-to9.70): 83-98 % of an embedder's paged relifts came from TLB generation advances; machine32_loops paged cells -2.6 % to +0.6 % |
| proof map | `x86jit-core/src/vm/legacy/proof_map.rs` `ProofMap` | Source; a mapping change drops every proof at use (`reconcile`), and the written log names the bytes of every recorded advance since the map's generation, an unrecorded one drops every proof | per-vCPU proofs that survive stores beside their bytes, indexed by 64-byte granule (proof_map.rs:62) | `reconcile` and `drop_written` (proof_map.rs:820, :830); every drop advances `version`, the ProofMap clock | paged: `MAX_BLOCKS` 1<<20 and `Vm::set_paged_proof_budget` (default 256 MiB per vCPU) (vm/legacy/paging.rs:12-17); unpaged: `MAX_PROOFS` 8192 and `MAX_PROOF_BYTES` 32 MiB (flat32.rs:84-90); second-chance sweep `make_room` (proof_map.rs:649) | `reference_on` | off: proof hits of the paged and the unpaged | `x86jit-tests/tests/legacy/machine_clocks.rs::proof_bytes::code_store` | Dependent::ProofBytes | 241c4cba (xj-to9.53): lifts per million steps 61,000 -> 0 in its retained-context cell; 944c417b (xj-to9.85): `drop_written` was 19.6 % self before the granule index |
| paged proof allocation budget | `x86jit-core/src/vm/legacy/proof_map.rs` `capacity_weight` | none; allocation accounting holds no guest fact | charges every retained proof allocation and pooled map/index backing, including spare capacity, using a measured System size-class and realloc-retention model | `prepare_paged`, `clear`, `release_paged_capacity`; capacity remains charged after proof eviction | `Vm::set_paged_proof_budget`, default 256 MiB per vCPU; an oversized proof runs uncached; backing is released when a lowered budget cannot hold it | `reference_on` | off: proof hits of the paged | `x86jit-core/src/vm/legacy/proof_map.rs::tests::paged_backing_shrinks_after_a_sweep_and_a_lower_budget_releases_it` | not converted | xj-to9.159: mean charge 2065.4 bytes/proof, about 1% above measured heap; component means within 3.1% on normal System; 1861 proofs at 256 MiB; details below |
| unpaged proofs | `x86jit-core/src/vm/legacy/flat32.rs` `Proof` | Source, Mapping, Selection; key is the dispatcher identity (`LegacyBlockKey`) | multi-instruction Flat32, Segmented and Checked blocks without a lift | as the proof map; `invalidate_translations` replaces the state (vm/legacy.rs:1643) | with the unpaged proof map | `reference_on` | off: unpaged Flat32/Segmented/Checked proof maps | `x86jit-core/src/vm/legacy/flat32.rs::unrecorded_advances_and_mapping_changes_drop_every_proof` | not converted | 4de10257 (xj-to9.56): protected farcall -1.2 to -3.0 %, farseg -1.3 to -1.8 % |
| paged identity table | `x86jit-core/src/vm/legacy/paging.rs` `retired` | Selection; an interned stamp keeps its id while retired, so an equal stamp never forks its proofs' keys | the paged proof identity of a stamp without interning it again | `invalidate` (Restore), `forget_dispatch_ids` (vm/legacy.rs:1637) | `MAX_CONTEXTS` 64 live, `MAX_RETIRED` 4096 retired, least recent use first (`retired_by_use`, vm/legacy/paging.rs:126) | `set_complete_paged_identity_for_test` | off: the paged selection reuse and the live-segment identity | `x86jit-tests/tests/legacy/legacy_paging.rs::paged_context_table_evicts_the_least_recent_identity_and_keeps_its_proofs` | not converted | 3cafeaee (xj-to9.104): lifts per step seg16:4096 200,003 -> 18, v86seg:4096 200,003 -> 17 |
| paged selection skip | `x86jit-core/src/vm/legacy/paging.rs` `synced` | Selection | a paged resolve that compares no stamp while the selection serial holds | `Execution::context_dirty` (vm/legacy.rs:1715) at every write of a stamped field outside a walk | one entry | `reference_on` | off: the selection-serial skip of the paged identity | `x86jit-tests/tests/legacy/machine_clocks.rs::selection_stamps::a20` | Dependent::SelectionStamps | 75ef58a2 (xj-to9.59): paged -10.5 %, farcall -11.3 / -13.0 %, V86 segment mix -11.9 / -12.4 % |
| paged lane slots | `x86jit-core/src/vm/legacy/paging.rs` `lane_slots` | ProofMap; the slot names the block's address and the map version it was filled at | a paged block's instruction table without rebuilding it from the IR (`lanes_for`, vm/legacy/paging.rs:357) | a version change refuses the slot; cleared at vm/legacy/paging.rs:418 and :852 | `LANE_SLOTS` 512, direct-mapped on the block address, a conflict replaces | `METADATA` | off: the paged instruction-table slots | `x86jit-tests/tests/legacy/machine_clocks.rs::lane_slots::proof_eviction` | Dependent::LaneSlots | adaca3de: paged protected16 at CPL 3 -9.4 / -8.7 % (the whole once-per-proof classification) |
| successor links | `x86jit-core/src/vm/legacy/links.rs` `Links` | Source, ProofMap, Selection, Run; a paged link checks its proof's pages against the TLB instead of the Tlb clock (links.rs:12-16) | the next block of a completed transfer without a resolve | `begin_run`, `invalidate_unpaged`, `drop_path` (vm/legacy.rs:1631, :1653) | `SLOTS` 32 plus `PAGED_SLOTS` 1024; a conflicting fill spares a used link once | `off` | off: successor links of every path | `x86jit-tests/tests/legacy/machine_clocks.rs::successor_links::run_boundary` | Dependent::SuccessorLinks | UNKNOWN |
| chain slots | `x86jit-core/src/code_lifetime.rs` `MachineTarget` | Lifetime | a compiled unit's successor entry and its chained DEFER's block after one dependent load | a suspension or retirement clears the unit's slots, then advances the epoch (`SlotIndex`, code_lifetime.rs:162) | one node per registered slot; descriptors freed after execution grace; pruning `PRUNE_STEP` 2, `COLLECT_PRUNE` 64 | `MachineJitMode` | absent | `x86jit-tests/tests/legacy/machine_clocks.rs::chain_slots::unit_retire` | Dependent::ChainSlots | UNKNOWN |
| return ring | `x86jit-core/src/jit_abi.rs` `RetStack` | Lifetime; the CS cache it was pushed under is a key compared at use (`Compiling::ring_base`, vm/legacy/compiled.rs:1248) | a compiled RET to its continuation without a lookup | a new epoch discards the frames (vm/legacy/compiled.rs:2917); `begin_run` (:1542) | `RET_STACK_LEN` 64 frames, the oldest overwritten | `MachineJitMode` | absent | `x86jit-tests/tests/legacy/machine_clocks.rs::ring::unit_retire` | Dependent::Ring | UNKNOWN |
| memo entry | `x86jit-core/src/vm/legacy/compiled.rs` `Slot` | Lifetime | a block's compiled entry and tier-up count, found by the block's address (decision-30 §6) | an entry admitted in an earlier epoch asks the lifetime again (`ExecutionGuard::admits`); `begin_run` empties the memo (vm/legacy/compiled.rs:1537) | `MEMO` 256, direct-mapped; a conflict moves the slot to the victim table | `MachineJitMode` | absent | `x86jit-tests/tests/legacy/machine_clocks.rs::memo_entry::unit_retire` | Dependent::MemoEntry | UNKNOWN |
| victim table | `x86jit-core/src/vm/legacy/compiled/enter.rs` `VICTIM_SETS` | Lifetime; a kept slot is a memo slot and is admitted as one; it holds its block weakly, so a dropped proof leaves it dead | the hotness of a slot a memo conflict evicted | freed when the code lifetime changes (vm/legacy/compiled.rs:1538); a dead slot is pruned when its set is scanned | 512 sets of `VICTIM_WAYS` 8, about 352 KiB per compiling vCPU, uncounted by the cache | none | absent | UNKNOWN | not converted | c68db943 (xj-to9.78): an embedder's compiled coverage 47.3 % -> 89.1 %, ~1,618 -> ~1,060 host instructions per step |
| admission memo | `x86jit-core/src/vm/legacy/compiled.rs` `Admission` | none; a function of the block's IR only, and the slot holds that IR weakly | the IR-only part of a slot's admission, once per slot | leaves with its slot | one per memo or victim slot | none | absent | `x86jit-tests/tests/legacy/machine_clocks.rs::admission_memo::code_store` | Dependent::AdmissionMemo | UNKNOWN |
| compiled view | `x86jit-core/src/jit_abi/machine.rs` `MachineTlb` | Tlb, Mapping; unpaged fills also assume the A20 line and the physical mask, and the view is emptied when they change (jit_abi/machine.rs:136-140) | compiled loads and stores without a walk or a region lookup | the TLB's view log clears the touched slots at every entry and probe (`ViewLog`, interp/legacy/paging.rs:639; `sync`) | `TLB_SLOTS` 256, direct-mapped on the linear page | `MachineJitMode` | absent | `x86jit-tests/tests/legacy/machine_clocks.rs::compiled_view::invlpg` | Dependent::CompiledView | UNKNOWN |
| operand view | `x86jit-core/src/jit_abi/machine.rs` `OperandView` | Tlb, Mapping; its storage is the compiled view's once a compiled run attaches it | interpreted operands without the checked path | `begin_memory` compares the mapping; `entry` reconciles and syncs with the TLB | as the compiled view | `without_operand_view_for_test` | off: the operand view | `x86jit-tests/tests/legacy/machine_clocks.rs::operand_view::invlpg` | Dependent::OperandView | UNKNOWN |
| string run state | `x86jit-core/src/jit_abi/machine.rs` `StringRun` | Lifetime; a chained string's result names the epoch it ran in (`StringChainResult::epoch`) | compiled MOVS, STOS and LODS singletons that chain | a result of another epoch is not followed | one per compiling vCPU | `STRING_RUN` | not-covered | `x86jit-tests/tests/legacy/machine_rep_strings.rs::a_rep_string_runs_compiled` | not converted | c785d29c (xj-to9.76): compiled paged string cells -25 to -76 % |
| paging TLB | `x86jit-core/src/interp/legacy/paging.rs` `Tlb` | none; it owns the Tlb clock, and its context (`translation_context`, interp/legacy/paging.rs:690) flushes it | translations without a page walk (an architectural structure, SDM Vol 3A §5.10) | CR3 load, INVLPG, a walk-input change, A20, Restore (`Tlb::on`) | `TLB_ENTRIES` 256, direct-mapped | none | kept: the paging TLB | `x86jit-core/src/vm/legacy/paging.rs::replacing_a_fetch_translation_still_expires_its_proofs` | not converted | UNKNOWN |
| segment classes | `x86jit-core/src/interp/legacy/paging.rs` `SegmentClasses` | none; valid while the six caches, CPL, EFLAGS.VM and CR0.PE are those it was computed from, kept by direct calls at every writer (interp/legacy/paging.rs:465-490) | the paged class predicate without reclassifying six segments | `Execution::forget_segment_classes`, `forget_paged_selection` | one per TLB | none | not-covered | `x86jit-core/src/vm/legacy/compiled/selection_tests.rs::a_completed_paged_load_rederives_class_and_advances_observation_stamps` | not converted | UNKNOWN |
| paged fast lanes | `x86jit-core/src/interp/legacy/paging.rs` `LaneWindows` | Tlb; a lane that replays puts back the TLB slots and generation it saved (interp/legacy/paging.rs:41-45) | deliveries, IRETs, refused instructions and read-modify-writes without the two-phase transaction | an access outside the proved windows stops the lane before any write and replays | 8 pages per lane | `without_fast_lanes_for_test` | not-covered | `x86jit-tests/tests/legacy/legacy_lazy_lane.rs::a_tlb_miss_abandons_the_lazy_access` | not converted | 42311a4e: far call through a gate -15.9 %, strings -20.3 %, os16 -9.1 % (aarch64 host instructions) |
| paged lowerings | `x86jit-core/src/interp/legacy/paging.rs` `STACK_WALK` | none; stateless lowerings of the paged walk (stack walk, single-pass faults, rollback groups, far transfers, string runs) | fewer passes per paged instruction | no state | no state | `without_optimizations_for_test` | not-covered | `x86jit-tests/tests/legacy/legacy_paged_insns.rs::stack_walk_matches_singletons_at_every_budget` | not converted | UNKNOWN |
| store filter | `x86jit-core/src/memory.rs` `CodeCover` | none; covers the source bytes of every live consumer, which nothing asserts | stores beside code queue no notice (xj-to9.116) | a lift covers its sources before its window closes (memory.rs:1080-1085) | `COVER_SLOTS` 4096 slots of 64-byte granules | `set_code_filter_off_for_test` | off: the CodeCover store filter | `x86jit-tests/tests/legacy/machine_store_filter.rs::stores_at_every_edge_of_a_code_byte_range` | not converted | e57fc594 (xj-to9.116): stores next to code -15 to -61 %, interpreted 1304 -> 593 |
| suspect units | `x86jit-core/src/cache.rs` `MachineUnit` | Source; a suspect runs again only after an equal fresh lift of its sources (`revalidate_machine_unit`) | a unit whose bytes were rewritten unchanged, kept instead of recompiled | a store into its sources suspends it; an absorbed write retires the suspects that bake it | `MACHINE_SUSPECT_CAP` 4096 suspects, oldest first (`suspect_order`) | none | absent | `x86jit-core/src/cache/tests.rs::suspect_machine_unit_requires_a_fresh_exact_lift` | not converted | UNKNOWN |
| lift images | `x86jit-core/src/cache.rs` `MachineLiftImage` | Source; valid for its key at the generation its owning proof validated | the bytes a unit was compiled from, for the equal-lift comparison | only the owning proof advances `validated` (cache.rs:518) | owned by proofs; no own bound | none | absent | `x86jit-core/src/cache/tests.rs::a_busy_retry_keeps_the_original_lift_image` | not converted | UNKNOWN |
| rewrite history | `x86jit-core/src/cache.rs` `RewriteHistory` | none; a heuristic: a collision forgets history, byte comparison and source generations grant entry (cache.rs:1158-1160) | pages a compiled store rewrote, for the compile policy | overwritten by a colliding page | `REWRITE_HISTORY` 16384 hashed slots | none | absent | `x86jit-core/src/cache/tests.rs::rewrite_history_is_bounded_and_only_follows_compiled_store_drops` | not converted | UNKNOWN |
| written log | `x86jit-core/src/cache.rs` `WrittenLog` | none; it is part of the Source clock: an advance missing from it wrote unknown bytes | the bytes behind recent generation advances, for selective proof drops | an advance appends; the oldest leaves | `WRITTEN_LOG` 256 advances | none | not-covered | `x86jit-core/src/vm/legacy/flat32.rs::unrecorded_advances_and_mapping_changes_drop_every_proof` | not converted | UNKNOWN |
| recycled blocks | `x86jit-core/src/cache.rs` `recycled` | none; blocks a code write dropped while nothing else held them, their op lists emptied | an op list a later lift refills instead of allocating | `take_recycled_block` | `RECYCLED_BLOCKS` 8 of at most `RECYCLED_OPS` 64 ops | none | not-covered | UNKNOWN | not converted | UNKNOWN |
| live fields | `x86jit-core/src/vm/legacy/live.rs` `LiveFields` | Source; a promotion advances it; a demotion advances no clock (`Event::Demotion`, the hole behind xj-to9.139) | repeatedly patched immediates and displacements read live instead of relifting | a lift that bakes a field demotes it; a patch into the opcode resets it | `MAX_WRITES` 1024 counts, `MAX_LIVE` 256 fields | none | not-covered | `x86jit-core/src/vm/legacy/live.rs::a_promotion_drops_a_proof_over_part_of_its_field` | not converted | ef36cb3c (xj-to9.46): machine32_smc_live -7.9 to -8.9 %, lifts per million steps 2,325 -> 0 |
| retained contexts | `x86jit-core/src/vm/legacy.rs` `RetainedContext` | Selection; an identity is reused only for an equal stamp | dispatcher identities, and so proof keys, stable across mode and segment round trips | `invalidate_translations` (vm/legacy.rs:1629) | `MAX_RETAINED_CONTEXTS` 256, LRU; `RECENT_CONTEXTS` 4 recent, oldest epoch first | none | kept: the recent dispatcher identities of unpaged contexts | `x86jit-core/src/vm/legacy/tests.rs::epoch_rollover_drops_populated_contexts_before_reusing_ids` | not converted | 241c4cba (xj-to9.53): retained contexts 64 -> 256 with the proof eviction, lifts per million steps 61,000 -> 0 |
| checked blocks | `x86jit-core/src/vm/legacy.rs` `MAX_CHECKED_BLOCKS` | Selection, Source; keyed by the dispatcher identity | one-instruction Checked blocks without a lift | the context LRU drops an evicted context's blocks; `invalidate_translations` | 4096 per vCPU, about 4-8 MiB | none | not-covered | `x86jit-core/src/vm/legacy/tests.rs::checked_blocks_stay_within_their_bound` | not converted | UNKNOWN |
| direct proofs | `x86jit-core/src/vm/legacy.rs` `DirectProofs` | Selection; qualified while `MachineContext` is unchanged, the Arc keeps the address from reuse | a Direct block's walk without rebuilding it | an edited entry, context-changing helpers and events, faults and reset clear it (vm/legacy.rs:957) | 8 slots, hashed on IP | none | not-covered | `x86jit-core/src/vm/legacy/tests.rs::replaced_direct_arc_revalidates_its_context_before_reusing_a_walk` | not converted | UNKNOWN |
| retry slices | `x86jit-core/src/vm/legacy.rs` `RetrySlices` | none; immutable slices of a source block held by Arc | an instruction retry's one-instruction slice without allocating it | a translation flush or an execution reset (vm/legacy.rs:1632) | `RETRY_SLICES` 8, round robin | none | kept: the retry slices | UNKNOWN | not converted | UNKNOWN |
| SMC retained pages | `x86jit-core/src/vm/legacy.rs` `smc_pages` | none; a heuristic over retired instructions | a self-modifying real-mode page keeps one-instruction lowering outside the shared cache | expires after `SMC_PAGE_WINDOW` 65536 retired instructions without a drop (xj-to9.106) | 16 pages, the oldest leaves first (vm/legacy.rs:1508) | none | not-covered | `x86jit-core/src/vm/legacy/tests.rs::twenty_bit_smc_pages_retain_blocks_outside_the_shared_cache` | not converted | UNKNOWN |
| twenty-bit retained blocks | `x86jit-core/src/vm/i8086.rs` `RetainedBlocks` | Source; a page whose bytes are unchanged returns | twenty-bit blocks of retained SMC pages, outside the shared cache | `clear` with the translation state | bounded; the least recently entered block leaves first | none | not-covered | `x86jit-core/src/vm/i8086.rs::retained_blocks_are_bounded_by_eviction_and_their_page_returns_when_unchanged` | not converted | UNKNOWN |
| hot pages | `x86jit-core/src/vm/legacy/compiled.rs` `HotPage` | none; a heuristic in retired instructions, cost only | stop compiling a page whose units keep dropping (decision-27 §2.5) | a page with no drop for `DEMOTION_WINDOW` 1<<20 instructions | 16 pages, least recent drop leaves first | none | absent | `x86jit-tests/tests/legacy/machine_j1_lockstep.rs::a_page_whose_units_keep_dropping_is_demoted` | not converted | UNKNOWN |
| direct suffixes | `x86jit-core/src/vm/legacy/compiled.rs` `suffixes` | none; a kept suffix holds its block weakly | a real-mode Direct block's deferred suffix built once per block and ordinal (decision-34, J5d) | a dead block's entry is replaced | `DIRECT_SUFFIXES` 16 | none | absent | `x86jit-tests/tests/legacy/machine_j5c_v86.rs::a20_off_segment_reload_cannot_chain_into_a_raw_deferred_suffix` | not converted | UNKNOWN |
| direct images | `x86jit-core/src/vm/legacy/compiled.rs` `direct_images` | none; lookup still requires a current registered proof | a requested Direct memo's image past a flush of its shared proof | `begin_run` and `clear_direct_images` (vm/legacy/compiled.rs:1524, :1335) | until the next run or reset | none | absent | UNKNOWN | not converted | UNKNOWN |
| shared translation cache | `x86jit-core/src/cache.rs` `TranslationCache` | Source, Lifetime | real-mode and twenty-bit blocks and compiled units shared by every vCPU | `invalidate_overlapping` drops the units a write overlaps | UNKNOWN | none | kept: the shared translation cache | `x86jit-core/src/cache/tests.rs::a_write_with_no_victims_leaves_the_epoch_alone` | not converted | UNKNOWN |
| bulk port strings | `x86jit-core/src/vm/device.rs` `StringSite` | none; a chunk ends before any page that is not plain RAM (code-tagged, watched, MMIO, ROM, unmapped, not translated by the TLB) and checks its far element's segment limit, so no element of it can fault | one handler call and one dispatcher turn per chunk of a REP INS or OUTS instead of per element (decision-36) | no entries: a site is read once, by the access that serves its element (`Run::access`) | one chunk: at most one page, a 4 KiB stack buffer | `reference_on` | off: bulk port strings | `x86jit-tests/tests/legacy/machine_bulk_strings.rs::chunks_end_before_memory_that_is_not_plain_ram` | not converted | UNKNOWN; a 512-byte sector of REP INSW: 256 handler calls -> 1 or 2 (`a_sector_costs_one_or_two_calls_instead_of_256`), host time not measured |
| segmented flag singletons | `x86jit-core/src/interp/legacy/machine_jit.rs` `segmented_flag_singleton` | none; stateless admission, existing unit Source and Lifetime proofs remain required | compiled Segmented PUSHF/POPF/CLI/STI singletons | no state | no state | `MachineJitMode` | absent | `x86jit-tests/tests/legacy/machine_flag_singletons.rs::segmented_flag_matrix` | not converted | flags -53.6 to -63.6%; worst cell +0.471% release / +0.461% perf; both profiles pass |
| direct flag singletons | `x86jit-core/src/interp/legacy/machine_jit.rs` `direct_flag_singleton` | none; stateless admission, existing unit Source and Lifetime proofs remain required | compiled Direct real-mode PUSHF/POPF/CLI/STI singletons | no state | no state | `MachineJitMode` | absent | `x86jit-tests/tests/legacy/machine_direct_flags.rs::direct_flag_matrix` | not converted | flags -22.74% release / -22.47% perf; all 231 cells within +0.5% in perf (worst +0.427%); release layout drift up to +9.439%; details below |

| compiled SS loads | `x86jit-core/src/interp/legacy/machine_jit.rs` `ss_load_singleton` | none; stateless admission, existing unit Source and Lifetime proofs remain required | compiled Segmented and Direct MOV SS, POP SS and LSS singletons, with MOV/POP inhibition returned to dispatch | no runtime state; compilation-local outcome bits leave with their unit | no runtime state | `MachineJitMode` | absent | `x86jit-tests/tests/legacy/machine_ss_loads.rs::segmented_ss_loads` | not converted | landing C vs `1e9d030a`: SS-load paths −45.0 to −53.7 %; 231 cells pass the two-profile +0.5 % gate ([data](../../bench/history/xj-to9.132-C.csv)) |

| compiled held instruction | `x86jit-core/src/vm/legacy/compiled.rs` `held` | none; call-local admission and existing Source/Lifetime unit proofs | one compiled Direct/Segmented instruction under STI or SS inhibition | existing call budget and dispatcher outcome consume the hold; no retained state | no state | `MachineJitMode` | absent | `x86jit-tests/tests/legacy/machine_ss_loads.rs::held_instructions_direct` | not converted | flags 20.4–26.0%, SS 38.1–39.9% fewer host instructions/step; 231-cell gate passes |

## Compiled SS loads (xj-to9.132, landing C)

[Decision-40](../decisions/decision-40%20-%20Compiled%20SS%20loads.md) is
proposed, pending the maintainer's acceptance. C has 271 product lines
(additions plus removals), one mechanism: SS singleton completion and inhibition
reporting. No runtime cache or state is introduced;
the compilation-local `ss_boundary` field has no clock. A tail-op test refuses
non-SS units before context validation. A separately specialized SS helper
preserves the data helpers' passing subset, and SS outcome construction stays
out of line so ordinary flag and data completions retain their default path. MOV/POP SS report both
holds through the existing whole-unit boundary result, including when a reload
leaves SS unchanged. A comparison of the selector and full SS cache before
and after the load requests reselection whenever the SS image changes; the
paged data-load retention rule cannot prove an SS load safe. LSS does not arm a hold (SDM Vol 3A
§7.8.3). The instruction under a hold remains interpreted (landing D).

`machine_ss_loads` compares full state, stops and RAM against the reference
interpreter: MOV register/memory, POP and LSS to DX/EDX or SP/ESP; both
operand sizes and stack widths; protected CPL 0/3 with paging on/off and
Direct real mode; A20 on/off; budgets 1–5. Selector faults compare #GP and
#SS, with a not-present DS control pinning #NP. Event witnesses inject IRQ,
NMI or TF after completion and require the held successor to remain interpreted.
A warmed same-selector descriptor reload asserts compiled SS completion when
its base changes, both with and without a B-bit change, then checks a compiled
stack access under the new image. Forced, delayed and background witnesses
require both MOV SS and POP SS to retire compiled.

The digest corpus now includes MOV SS, POP SS and LSS in Direct, unpaged
Segmented CPL 0 and paged Segmented CPL 3 programs. Only `aarch64.txt` was
re-blessed with `X86JIT_BLESS_DIGEST=1`. Its 18 added units are
`ss/{direct,segmented,paged}/{mov,pop,lss}/{00,01}`: MOV/POP prefixes plus
the SS units, and LSS units plus their successors. All 302 existing units
retain their hashes; the total is now 320. `x86_64.txt` is unchanged and
awaits the supervisor's CI regeneration.

### Measurement

Measured on aarch64 macOS with Rust 1.98.1. Production binaries (no test
hooks), candidate versus main `1e9d030a`, use the same toolchain in
`release` and `perf`. Base/candidate processes
are interleaved with ASLR disabled, four processes at a time. Each cell
has three process medians per side. Machine cells use three rounds of
500,000 steps; the standard loop gate uses divisor eight and three rounds
(straight-line: divisor one, seven rounds), and store probes use 200,000
iterations of sixteen stores. Standard-gate bimodal cells are topped up
to seven processes and compared by mode. The host may be loaded; the
metric is host instructions per guest step.

`machine32_loops ssloads`, host instructions per guest step
(release; perf):

- `machine-real16-bg`: 957.658 → 519.055 (−45.800 %);
  914.951 → 502.885 (−45.037 %).
- `machine-protected16-bg`: 1160.455 → 614.044 (−47.086 %);
  1128.868 → 592.439 (−47.519 %).
- `machine-paged16-cpl3-bg`: 1261.605 → 586.017 (−53.550 %);
  1218.582 → 563.756 (−53.737 %).
- `machine-protected32seg-bg`: 1168.504 → 612.054 (−47.621 %);
  1137.188 → 590.347 (−48.087 %).

All 231 cells (144 loop, eight store-probe and 79 Machine) are within
+0.5 % in at least one profile. The worst better-profile delta is
+0.225 % (`leave`, `machine-protected16-bg`). The standard campaign
reports DRIFT: 27 cells overall exceed +0.5 % in release alone, including
application-real16 `call-ret` at +2.208 % (perf −0.015 %); none exceeds
it in both profiles. No gate exception is used. Process samples, medians
and gate deltas for both profiles are in
[`xj-to9.132-C.csv`](../../bench/history/xj-to9.132-C.csv).

The release random Machine campaign runs 2,000 seeds per class in two
non-overlapping ranges (0–999 and 1000–1999), through Forced, Delayed and
Background, plus Scripted in the protected class. All 6,000 seeds pass.
Validation passes: 2,020 legacy tests in each of debug and release (six
ignored), 742 core-library tests (three ignored), 178 Python script tests,
all-target/all-feature clippy with warnings denied, and formatting. The
slow-test list includes the three slow SS witnesses and the expanded digest;
its generated nextest configuration is synchronized.

## Direct flag singletons (xj-to9.132, landing B)

[Decision-39](../decisions/decision-39%20-%20Direct%20compiled%20flag%20singletons.md)
is proposed, pending the maintainer's acceptance. B adds 81 product lines
(additions plus removals), one mechanism and no new cache, state or clock.
Compilation requests in an admitted context isolate PUSHF/POPF (16 or 32
bits), CLI and STI in the Direct resolver. The lowering reuses the existing
flag-image, flag-load, whole-operand paragraph-stack gate and boundary result.
Direct means canonical real mode on the 386/486. Big real and V86 are Checked;
Flat32 and protected Segmented keep their existing admission. The existing
masked-bus refusal for A20 off with a selector above F000h is retained.
Split prefixes keep their original interpreter walk, including its SMC behavior.
A Shared walk that fails after an STI singleton reports its existing STI state
back to the dispatcher. SS-load completion (C) and compilation under STI/SS
holds (D) remain deferred.

`machine_direct_flags` compares the subject with the reference interpreter
at every call: both models and operand sizes, all IOPL values, IF and VIF/VIP
images, nonzero SS, upper ESP preservation, stack-limit faults and A20 on/off
(including operands crossing the A20 boundary). IRQ, NMI and TF are injected
at successive boundaries. By-value witnesses pin real-mode flag images and
IOPL-independent IF/IOPL loads. Forced, delayed and background witnesses
require seven of eight loop instructions to retire compiled without helper
defers; the NOP under STI's hold remains interpreted. A separate witness
requires the compiled STI's held INC to be charged to the dispatcher shadow
refusal and IRQ readiness to resume afterwards. The permanent
`machine_random::direct_flag_splits_preserve_walk_and_sti_fault_state` witness
replays seeds 879, 974, 1330 and 1391 in forced, delayed and background modes;
these pin self-modifying strings and a failed transfer under an STI hold.

Only `aarch64.txt` was regenerated with `X86JIT_BLESS_DIGEST=1`. Changes:

- `random/c0/s3/03@400c`: the CLI unit now ends before PUSHF.
- `random/c0/s3/04@400d`: newly compiled PUSHF16.
- `random/c0/s3/09@401b`: newly compiled POPFD.

The old c0/s3 ordinals 4–7 become 5–8, and old ordinal 8 becomes 10;
these units retain their hashes. Every other unit is identical. Total:
300 -> 302 units. `x86_64.txt` is unchanged and awaits the supervisor's CI refresh.

Performance against `d1f572bd`, Rust 1.98.1, ARM64 macOS, ASLR off,
default QoS: 144 standard loop cells, eight store-probe cells and the same
79 supported Machine cells as A. Each side uses three interleaved processes;
Machine processes use three rounds of 500,000 iterations. The standard
campaign expands workloads with two instruction-count modes to seven
processes per side. No final Machine cell needed that extension.

Real-mode flag host instructions per step:

- release: 729.600 -> 563.711 (-22.737%); worst of all 231 cells +9.439%.
- perf: 697.642 -> 540.890 (-22.469%); worst of all 231 cells +0.427%.

Every cell satisfies the required +0.5% limit in at least one profile;
all 231 satisfy it in **perf**. The standard campaign reports **DRIFT**,
because 80 standard cells exceed +0.5% in release alone. The largest release
increase is call-ret on machine-i8086. This is recorded rather than waived:
the one-codegen-unit profile meets the requested gate. The final per-cell
medians, process samples, mode flags and conservative gate deltas are in
[the CSV](../../bench/history/xj-to9.132-B.csv).

The first split changed an opaque prefix into a Shared walk, changing SMC
behavior in seeds 879 and 1391. Preserving the original walk fixes both.
Seeds 974 and 1330 exposed the dispatcher's stale STI state after a failed
Shared transfer; the existing walk's reported STI state now reaches the
failure branch. Gating that propagation to the Machine dispatcher and
keeping it in the failure branch avoids successful-turn checks. These are
part of the singleton boundary mechanism, with no additional runtime state.

Validation: formatting and all-target/all-feature clippy with warnings denied
pass. Both full legacy profiles pass 2,014 tests (six ignored); the core
library passes 740 (three ignored); all 178 script tests pass. Release seeds
0–1999 pass in each random Machine class without exclusions. The Direct
class was rerun after fixing the four failing seeds; protected and V86
classes retain their existing paths. The permanent four-seed regression
passes in debug and release. One new regression and nine existing witnesses
exceeded three seconds in loaded debug runs and were added to the slow list,
regenerated with `scripts/test-tiers.py sync`. The native ARM64 digest matches
its 302-unit expectation. The standalone core linker witness passes with the
working compiler wrapper first on PATH; Nix evaluation was sandbox-blocked.

## Segmented flag singletons (xj-to9.132, landing A)

The landing sequence is A: Segmented flag singletons; B: Direct flag singletons;
C: SS-load completion and its shadow result; D: compilation of the single
instruction under an STI/SS hold. Each landing has a 400-product-line ceiling,
one mechanism and its own optimization row. Only A is implemented here.
A touches 162 product lines (107 engine, 55 benchmark), counting additions and
removals; it adds no cache or runtime state. Decision-38 is proposed, pending
acceptance. The benchmark adds flag and SS-load loops, checks their retirement,
and drains background compilation during warm-up on both sides.

The ARM64 digest was regenerated only with `X86JIT_BLESS_DIGEST=1`. Its exact
semantic changes are:

- `random/c1/s3/05@5003`: newly compiled 16-bit POPF.
- `random/c2/s3/04@5000`: the paged prefix now ends before the CLI singleton.
- `random/c2/s3/05@5004`: newly compiled CLI.
- `random/c2/s3/06@5005`: newly compiled 16-bit PUSHF.
- `random/c2/s3/09@5013`: newly compiled 32-bit POPFD.

The other seed-3 rows only change ordinal: c1's old ordinals 5–12 become 6–13;
c2's old `05@5006`, `06@6200`, `07@5015` become `07@5006`, `08@6200`,
`10@5015`. Their hashes are identical. Every other unit is identical. The total
is 296 -> 300 units. `x86_64.txt` still requires a native refresh: the available
toolchains have no x86-64 Darwin standard library, the download host is
unreachable, and cross-normalization does not reproduce the native baseline.

Performance: base `6a0b46b2` against the working tree, Rust 1.98.1,
ARM64 macOS, ASLR off, default QoS. The standard `perf-campaign.sh` protocol
covers 144 loop cells and eight store-probe cells. The additional
`machine32_loops` matrix covers 79 supported workload/path cells: register,
memory, near/far calls, segment loads, LEAVE, flags and SS loads on the nine
background Machine paths. Both profiles use three alternating processes per
side and three rounds per Machine process, 500,000 iterations. No Machine
cell's process spread exceeds 0.5%, so no bimodal fallback is needed.

The first A version scanned every IR op before rejecting a non-flag singleton.
That added +0.65–0.73% to four far-transfer cells, +1.43–1.50% to two LEAVE
cells and +1.48–1.66% to three SS-load cells, in both profiles. An inlined
constant-time tail-op test removes that scan from rejected units. All 231
final cells pass **in both profiles**. The Machine worst is SS loads in
protected16, +0.470504% release; LEAVE in protected16, +0.461226% perf.
The standard gate worst is +0.078626% release / +0.085411% perf.

Flag host instructions/step, release and perf respectively:

- protected16: 1068.485 -> 486.873 (-54.433%); 1027.963 -> 477.198 (-53.578%).
- paged16 CPL 3: 1217.132 -> 443.153 (-63.590%); 1160.271 -> 431.360 (-62.822%).
- protected32seg: 1068.023 -> 485.481 (-54.544%); 1027.525 -> 475.806 (-53.694%).

[The per-cell CSV](../../bench/history/xj-to9.132-A.csv) retains the initial
and final phases, including every formerly blocking cell.

Validation on ARM64: formatting and all-target/all-feature clippy with warnings
denied pass; 2,007 legacy tests pass in each of debug and release (six ignored
in each); the release run covers seeds 0–1999 of all three `machine_random`
classes. All 740 core library tests and 178 script tests pass. Five new tests
are in the slow list, regenerated with `scripts/test-tiers.py sync`. The native
ARM64 digest matches its 300-unit expectation in debug and release. No accepted
decision text was changed.


## Paged proof storage (xj-to9.157)

`machine_game_census::paged_proof_storage_breakdown` runs the existing 512-routine
working set with identity paging, timer interrupts and device traffic, comparing
background compilation with interpretation at every embedder call. Both retain
1,861 proofs. The test-hooks accessor `Vcpu::paged_proof_storage_for_test` reports
retained allocations once per proof; the census checks their charged sum against
the proof map. Measurements below use release Rust 1.98.1 on aarch64 macOS.

The baseline's bytes per proof (mean / p50 / p90):

- IR operations (`IrOp` = 72 bytes): 937.2 / 936 / 1584 (charged: yes).
- IR capacity slack: 0 / 0 / 0 (charged: yes).
- `IrBlock` header: 56 / 56 / 56 (charged: yes).
- Instruction table (`Insn` = 16 bytes): 208.3 / 208 / 352 (charged: yes).
- Source-index membership: 88 / 88 / 88 (charged: yes).
- Retained lift image: 0 / 0 / 0 (charged: yes).
- **Total charged**: **1289.5 / 1288 / 2080**.
- Inline `Proof`: 128 / 128 / 128 (charged: no).
- Page payload: 16 / 16 / 16 (charged: no).
- IR/table/page Arc headers: 48 / 48 / 48 (charged: no).
- Registration page-set allocation: 104 / 104 / 104 (charged: no).
- Test-only source ranges: 36.4 / 48 / 48 (charged: no; absent in production).

The reported source-index capacity is 187,840 bytes (100.9 per proof), **overlapping**
the charged 88 bytes, not another additive component. The hash map also holds a
second 56-byte key and 24 bytes of entry bookkeeping per production proof, beside
its inline `Proof`; spare buckets, control bytes and allocator overhead are
additional. The registration allocation was measured with a throwaway counting
allocator around the same `BTreeSet<u64>`: one or two pages request 104 bytes on this
toolchain. The inline set and shared registration handles are already in `Proof`.
This is the existing charged-budget contract, not an RSS estimate.

Lane slots and successor links share Arc payloads with the proof; they do not copy
the IR, table or pages. A lane-slot miss can populate one scratch table per vCPU;
that capacity is outside the proof budget. `LiveFields` is VM-wide and allocates
nothing per proof. Its live operands reside in the already counted IR. Test-only
source ranges are a separate copy of the registered ranges.

The mechanism truncates the published table after its last `InsnStart` entry.
Only instruction markers index it; the final entry still records the full IR end.
Scratch construction, entry layout, classification and execution indexing stay
the same. The existing weight formula multiplies the actual Arc slice length by
`size_of::<Insn>()`, so it charges exactly the retained table payload.

After truncation, instruction tables use **95.0 / 128 / 160** bytes per proof and
total charged weight is **1176.2 / 1096 / 1888** bytes: **8.8% less on the mean**.
The other components and proof count are unchanged. Table percentiles and total
percentiles describe their own sorted distributions, so they need not add.
`IrOp` and `Insn` retain their original sizes.

Performance compares release `machine32_loops` binaries with `--features test-hooks`,
base b36fb31a against the worktree, using retired host instructions per guest step.
Each path uses seven separate processes per side, alternating base/candidate order,
three serial rounds per process and 500,000 iterations (50,000 for V86 #GP's CX
counter). The reported cell statistic is the median of those 21 samples. This
checkout's perf gate uses `real16_loops` and a store probe; neither defines paged
legacy cells. Application IR and execution are unchanged by this mechanism.

The 89 cells across 13 paged paths range from -0.021% to +0.180%. The largest
final increase is background CR3 switching: **56.810 -> 56.912 instructions/step**
(+0.179546%). The forced-JIT CR3 cell initially measured 56.013 -> 56.127 (+0.203524%);
a longer seven-process, three-round run at 3,000,000 iterations measured
**55.953 -> 56.018** (+0.116169%). No other cell was repeated. Both phases are
retained in [the per-cell CSV](../../bench/history/xj-to9.157-paged-proofs.csv);
the longer phase is the final result for that cell. All final cells are within
+0.2%. The interpreter, segmented, CPL-3, background and V86 #GP paths are included.

Validation: formatting and all-target/all-feature clippy pass; 1,998 legacy tests
pass in each of debug and release, 740 core library tests and 270 Cranelift tests
pass, and all 178 script tests pass. Generated-unit digests match without blessing.


## Paged proof allocation budget (xj-to9.159)

The default is **256 MiB per vCPU**. Honest charging of the measured **42K-proof
menu working set**, with about **4.2 KB real heap per large OS block**, needs more
than 128 MiB. The new default provides working-set headroom; `IrOp` is unchanged.
The preceding xj-to9.157 section records the earlier payload-only accounting.

The final model replaces the initial conservative calibration (3779.2 charged
bytes/proof). It uses the System allocator's measured size classes: on macOS,
four bins per doubling, a 16-byte minimum and a 16-KiB large-allocation quantum.
At class boundaries it also accounts for the usable class with a 16-byte
profiling/alignment offset, excluding the offset itself. glibc rounds request + 8
to 16 bytes with a 32-byte minimum chunk, then excludes 8 header bytes. It also
charges the 16-byte remainder a reused chunk can retain when that remainder is
too small to split: a 72-byte request can expose 88 usable bytes. At the default
128-KiB mmap threshold, the model takes the larger of that arena bound and
page-rounded mmap storage (with its 16-byte header), using the host page size.
Registration nodes use the same allocation model. The model is stated beside
`allocation_weight`; it estimates retained heap, not process RSS or arbitrary
custom allocator metadata.

A full retained-allocation probe of the 1,861-proof release census measured
**2,046.0 bytes/proof on macOS against 2,065.4 charged (+0.95%)**, including
diagnostic source ranges and shared backing counted once. Applying the glibc
model to the same allocation requests predicts **2,018.3 bytes/proof**, about
5.0% above nominal glibc usable sizes with 4-KiB pages; this is a projection,
not a Linux allocator measurement. The census allows the 16-byte small-chunk
slack per component, while the combined measured ops/Arc charge retains its
10% limit. Host-independent unit tests pin both models and mmap page sizes.

`shrink_weight` keeps the original macOS class above half the original request;
glibc retains a remainder smaller than its 32-byte minimum chunk. Actual realloc
histories pin the cases 1440 -> 864 (1536 usable throughout), 1872 -> 1080 (2048
throughout), and 2304 -> 1224 (1280 normal System, 2544 under lite). The last case
costs one extra native class in the model rather than doubling every IR allocation.
**`resolve_cold` shrinks only `IrBlock.ops`**; fetch-validation snapshots are
transient. No IR representation change or boxing is made.

Hash-table bucket counts are recorded after reservation and survive deletion,
which can lower `HashMap::capacity()` without releasing backing. The byte charge
includes actual reserved buckets, control bytes, slabs, free slots and headers.
Images' two tables are released with their backing records. Registration models
bulk-built BTreeSet leaves and internal nodes (104 and 200 requested bytes,
112 and 224 normal macOS usable bytes). A counting allocator checked the tree
model at 0, 1, 2, 11, 12, 23, 24, 100, 143, 144, 1000 and 2048 pages.
`capacity_weight` names no clock: it accounts allocation, not guest validity.

Release Rust 1.98.1 on aarch64 macOS, using the existing 512-routine I80386 game
census: **1,861 proofs at 256 MiB** in both background and interpreted runs.
Bytes/proof below are mean / p50 / p90; pooled backing is uniformly amortized.

- **IR ops:** charged 1057.8 / 1024 / 1792; heap 1057.1 / 1024 / 1792.
- **IrBlock Arc:** charged 80 / 80 / 80; heap 80 / 80 / 80.
- **Instruction-table Arc:** charged 119.8 / 160 / 192; heap 119.8 / 160 / 192.
- **Page-list Arc:** charged 32 / 32 / 32; heap 32 / 32 / 32.
- **Source registration:** charged 112 / 112 / 112; heap 112 / 112 / 112.
- **Lift image:** charged 0 / 0 / 0; heap 0 / 0 / 0 (none retained here).
- **Map/index backing:** charged 627.4 / 627 / 628; heap 608.7 / 608.7 / 608.7.

The final charge is **2065.4 / 1923 / 2884 bytes/proof**, **3,843,696 bytes
(3.67 MiB)** in total, including **36.4 / 48 / 48** charged bytes of test-only
source copies. Excluding those diagnostic payloads, the seven components above
sum to **2029.0 charged versus 2009.6 measured bytes/proof**: about **1%** overhead.
The largest component-mean margin is **3.1%** for pooled backing. Every measured
owned allocation is charged at least its usable size. The census remains
unsaturated; the 256 MiB choice comes from the maintainer's larger 42K-proof
working set, not this small fixture.

The throwaway counting allocator delegates alloc/realloc/zeroed alloc/dealloc
unchanged to System and associates live owners with requested and usable sizes.
Both normal System and `MallocStackLogging=lite` probes pass. The latter reports
1041.8 B/proof of IR and 627.4 B/proof of pooled usable backing; normal-System
means are above. The census now ratchets individual owned allocations against
`malloc_size` on macOS / `malloc_usable_size` on glibc, and limits component mean
charges to +10% with integer-byte rounding. Profiler-reported usable sizes can
use a different convention for small headers; full data is in
[the measurement CSV](../../bench/history/xj-to9.159-proof-memory.csv).

VM-wide tracking, reconciliation scratch, external Arc owners, successor links,
compiled code and arbitrary custom allocator overhead have separate lifetimes
and are outside this proof-storage estimate. The unpaged map retains its 32 MiB
budget. The test-hooks pointer/charge accessors remain useful for allocator
attribution; the temporary allocator probe is removed after measurement.

Validation: formatting; all-target/all-feature clippy with `-D warnings`; 743
core library tests; 2,014 legacy tests in each of debug and release; 178 Python
script tests. Host unit digests match without blessing. Debug tests over three
seconds are in the synchronized slow list. Both allocator probes pass. The
temporary probe and build/scratch directories were removed.

## Compiled held instruction (xj-to9.132, landing D)

[Decision-41](../decisions/decision-41%20-%20Compiled%20instruction%20under%20an%20interrupt%20shadow.md)
was accepted by the maintainer on 2026-12-04. D changes 104 product lines
(additions plus removals), one mechanism, with no new state, cache or ABI.
Existing ordinary Direct and Segmented units and supported flag/SS singletons
can enter under STI/MOV SS/POP SS inhibition when they fit the existing
whole-unit budget. Quiet entries reuse
the ordinary budget; pending events and other forced boundaries retain their
one-step cap. Singletons can compile there; larger units keep the budget
fallback. Native instruction bodies are unchanged. REP/string units retain
their existing interpreted element scheduling while a hold is active.

The dispatcher checks pending events against the live shadows before entry.
Native units deliver no asynchronous events internally. A quiet completed
prefix consumes inhibition and clears its call-local one-step boundary term
before the existing chain checks or a deferred suffix: the quiet-entry
predicate proves that no other one-step term was set, keeping the ordinary
completion fast path valid. A pending-event entry retains its one-step
epilogue. Flag/SS singleton outcomes keep incoming inhibition until ordinary
completion, so consecutive SS loads cannot extend IRQ inhibition. Interpreter fallbacks and a
defer before native retirement keep their one-step cap. A fault reported
before first retirement preserves the reference interpreter's pre-delivery
inhibition; a later fault cannot revive it after a completed instruction or
REP element. Exception delivery keeps its existing shadow cleanup.

Witnesses compare full state, memory, step results and IRQ/NMI readiness with
the reference interpreter: both models, Direct, Segmented and paged CPL-3
Segmented code, code/stack widths 16 and 32, budgets 1–5, and IRQ/NMI/TF
injected before the shadowing instruction, before its successor and after it.
ALU, load, store, PUSH, POP, STI and MOV SS singletons assert native retirement
under the hold, including IRQ/NMI/TF-pending entries where the event is held.
Multi-instruction and faulting DIV cases check budget fallback
and faults after a native prefix. Additional cases cross the A20 alias, fault
REP before or after a completed element, and establish a fresh POP SS hold
after a quiet chain or paged deferred prefix. Steady shadow loops require
near-complete native retirement through Forced, Delayed and Background tiers.
Consecutive STI and SS loads do not extend IRQ inhibition (SDM Vol 2B §4.3
STI; Vol 3A §7.8.3). The reference's separate consecutive-load NMI policy is
preserved (spec.md §17.10).

Only `aarch64.txt` was re-blessed with `X86JIT_BLESS_DIGEST=1`. All 320 existing
unit hashes remain unchanged; 6 held-successor units bring the total to 326.
`x86_64.txt` is unchanged. Added unit IDs:

- `ss/direct/mov/02@1004`.
- `ss/direct/pop/02@1002`.
- `ss/segmented/mov/02@1004`.
- `ss/segmented/pop/02@1002`.
- `ss/paged/mov/02@1004`.
- `ss/paged/pop/02@1002`.

Measurement: [interleaved process medians](../../bench/history/xj-to9.132-D.csv)
against main `391d59b003dd4bb3402be4c56958f5a45e0f28e5`, on AArch64,
Rust 1.98.1, in release and perf profiles. Five processes per side and cell,
alternating side order, with three rounds per process (seven for straight-line);
bimodal cells receive seven processes and the established like-mode comparison.
All 231 cells meet +0.5% in at least one profile. Every cell passes in perf;
the worst better-profile increase is +0.3905% (`segload`, protected 32-bit
Segmented). Raw whole-process medians also meet the gate without an exception.
Release-only increases remain recorded rather than hidden by an aggregate.

Across the real 16-bit, protected 16-bit, paged 16-bit CPL-3 and protected
32-bit Segmented cells in both profiles, flags loops use 20.36–25.96% fewer
host instructions per step; SS loops use 38.12–39.92% fewer.

The CSV also retains the rejected native per-instruction budget-check experiment:
its ordinary register loops cost about 6% more in both profiles. No part of
that code remains; the final mechanism reuses existing whole-unit admission,
return codes and instruction bodies.

Validation: formatting; all-target/all-feature clippy with `-D warnings`;
746 core library tests; 2,026 legacy tests in debug and 2,026 in release;
178 Python script tests; 2,000 release seeds in each of the three random
Machine classes (6,000 total), through Forced, Delayed and Background tiers,
plus Scripted for Flat32. All pass. The pending-event matrix requires native
retirement of eligible held singletons, and the fresh-hold witness
requires quiet unpaged chaining. Debug tests over three seconds are in the
synchronized slow list. Digest verification passes with the six additions
listed above and no changed existing unit hashes.

### Interpreter dispatch cost (xj-to9.161)

Decision-41's second budget let LLVM move a compiled-call argument setup into
ordinary interpreted turns. AArch64 release disassembly of `run_dispatch`
shows an extra `mov x6, x23` before the `ctx.ret_stack` test: one host
instruction per three-instruction served-store loop. The quiet predicate was already behind compiled entry. Keep the quiet budget and its
compiled call together in out-of-line `held_progress`; its leading arguments
match `machine_progress` so it tail-calls that entry in both profiles.
Admission, hook ordering, hold consumption, native unit bodies and
decision-41's event ordering are unchanged.

[Process medians](../../bench/history/xj-to9.161.csv) and
[build hashes, controls and disassembly counts](../../bench/history/xj-to9.161.json)
compare parent `90b722a3`, `7cfc9ef7`, untouched main `349c1335` and this fix
on AArch64 macOS, Rust 1.98.1. The `machine_interpreted` probe,
`83900000 1 plain vga 386/real16`, verifies exact retirement and zero compiled
units while serving stores at A0000h. Host instructions per guest instruction:

- release: 90b722a3 508.735536, 7cfc9ef7 509.072896, fixed 508.743418
  (+0.0015% against the parent);
- perf: 90b722a3 496.400290, 7cfc9ef7 495.079696, fixed 496.070863
  (-0.0664% against the parent).

Release reproduces a +0.0663% cost. Perf had favorable code-generation
drift at `7cfc9ef7`; the fix is +0.2026% against untouched main there, while
remaining below the parent's count.

All 232 gate cells (231 plus `cr3switch`) pass against main: largest increases +0.0214% release and +0.0188% perf, within
sample noise. All eleven served-store model/path cells are recorded.
Three interleaved processes per side disable ASLR, three rounds (seven
for straight-line), the gate's divisors/store counts, and 100,000 Machine
iterations. Gate workloads with an initial increase above 0.02% receive seven
processes; no cell is bimodal.

Validation: fmt; all-target/all-feature clippy; 752 core and 178 Python tests;
2,028 legacy tests in debug and release; 2,000 seeds per Machine class. Unit
digests are unchanged without blessing.

## Proof image slots (xj-to9.160)

The paged map's key is 56 bytes; `Proof` is 128 bytes and is stored inline.
A production `(Key, Entry<Proof>)` is 208 bytes (224 with diagnostic sources).
Its other hash tables hold `(u64, u32)` granule and context-group chain heads
(16 bytes), `(usize, Key)` IR-to-key entries (64 bytes), and
`(Key, (usize, Arc<MachineLiftImage>))` image owners (72 bytes). Nodes (32 bytes),
keys (56 bytes) and free slots (4 bytes) are vectors, not hash tables. The
separate paging-context/stamp maps are bounded by 64 live and 4096 retired
contexts; `prepare_paged` does not reserve them.

The single mechanism replaces the two image tables' copies of the proof key
with the existing `Entry::slot` (`u32`). They become `(usize, u32)` (16 bytes)
and `(u32, (usize, Arc<MachineLiftImage>))` (24 bytes). A source slot is unique
among resident proofs. Both image indices leave before the slot is released,
so a replacement, group removal, sweep or clear cannot attach an old image to
a reused slot. The proof-hit table and lookup are unchanged; image insert,
lookup and removal hash one integer in place of a full proof key. There is no
new allocation or cache. Sparse image populations still reserve only image
entries, not a vector indexed by every proof slot.

`prepare_paged` continues to charge backing before insertion, using the new
entry types, retained bucket counts, control bytes and allocator classes.
Eviction releases entries, not capacity; `release_paged_capacity` releases
backing when a reduced budget cannot hold it. No capacity is discounted while
its allocation remains live.

The release game census has 1861 proofs in each of background and interpreted
runs, with no retained images. Its main table has 3584 capacity / 4096 buckets
(45.4% occupancy), and its granule table has 259 entries / 448 capacity / 512
buckets (50.6%). The group and image tables are empty. Main/granule requests
are 921608 / 8712 bytes; their charges are 933888 / 10240. Nodes, keys and free
slots have capacity 2048 and request 65536 / 114688 / 8192 bytes. Total pooled
charge remains 627.4 bytes/proof: this fixture does not benefit from image-key
compaction. The existing owned-allocation census still checks usable sizes via
`malloc_size` on macOS and `malloc_usable_size` on Linux.

The synthetic census uses actual paged key/proof layouts, 43000 resident
proofs, an image per proof, 128 groups and one 80-byte source range per proof
at 64-byte strides. Payload Arcs are shared deliberately: only backing is
being measured. A second case grows to 70000 then removes 27000 proofs.
Hash tables have an 87.5% maximum load; fresh 43000-entry tables reserve 57344
capacity / 65536 buckets, for 65.6% occupancy. After the high-water case they
retain 131072 buckets, for 32.8% occupancy; tombstones can lower `capacity()`
without releasing any buckets. Nodes/keys/free-slot vectors then retain
262144 / 131072 / 131072 elements, requesting 15.5 MiB together, close to the
embedder's 15.6 MiB attribution. Reservation does not allocate a key or node
individually per insert: slots and nodes are reused from free lists.

The five logical tables explain the possible table families, not an allocator
stack trace's count of live allocations across vCPUs. The synthetic retained
hash backing is smaller than the reported 54.0 MiB; source-granule population,
image density, vCPU count and actual historical bucket counts are needed to
attribute that difference. The new diagnostic hook reports each family's
len, capacity, retained buckets, entry size, requested bytes and charge, so
those quantities can be collected in an embedder without guessing from len.

Charged hash backing, excluding the unchanged vectors and small boxed index
headers, on release Rust 1.98.1 / aarch64 macOS:

- Fresh backing: 22.817 -> 16.817 MiB; 556.4 -> 410.1 B/proof;
  6 MiB saved (26.3%).
- After 70000 high-water: 45.567 -> 33.567 MiB; 1111.2 -> 818.6 B/proof;
  12 MiB saved (26.3%).

Raw requested table storage is 554.9 -> 408.6 B/proof fresh and
1109.6 -> 817.0 B/proof after the high-water case. Whole pooled charges,
including vectors and boxed index headers, are 32101616 -> 25810160 bytes
fresh and 64083184 -> 51500272 bytes after high-water. The budget tracks the
larger size-class charge, not just the requested payload. Per-family counts,
loads and bytes are in [the storage CSV](../../bench/history/xj-to9.160-table-storage.csv).
The 54.0 MiB embedder result is an independent workload measurement, not
reproduced by this synthetic fixture; the 12 MiB saving applies when both image
tables retain 131072 buckets, not to an arbitrary five profiler allocations.

A temporary instruction probe around the actual paged `ProofMap` operations
used seven alternating fresh processes per side, production release layouts,
43000 fresh inserts or 70000 inserts followed by removal to 43000, 4.3 million
key constructions/lookups, and a sweep down to one proof. Median host
instructions per operation (base 90b722a3 versus candidate) are in
[the hot-path CSV](../../bench/history/xj-to9.160-table-hot-paths.csv): insert
-6.21% / -5.01%, lookup fixture -11.24% / -11.50%, eviction -9.14% / -7.55%
(fresh / high-water). The lookup fixture includes key construction and its
inlined caller; its change is not an extra proof-hit mechanism. The temporary
counter probe was removed; the large-map census and lifetime/budget assertions
remain.

The final release `machine32_loops` comparison covers **113 cells across all
13 paged paths**, including forced/background compilation, CPL-3, segmented,
CR3 switching and V86 #GP. Seven fresh processes per side alternate base and
candidate order, with three serial rounds per process: 21 samples per cell.
Initial runs use 500000 iterations (50000 for V86 #GP), with up to four
processes at once and process-local host instruction counters. Four initial
V86-background misses (register, memory, callret, farseg) have overlapping,
bimodal distributions on both sides. Only those misses were repeated,
serially at 3000000 iterations with the same 21-sample protocol; their final
deltas are -0.0020% to +0.0005%. Initial and longer phases are both retained
in [the per-cell CSV](../../bench/history/xj-to9.160-paged-tables.csv).
Every final cell is within +0.2%; the largest increase is V86-background
segmix, **529.140 -> 530.073 host instructions/step (+0.176324%)**.
Guest instruction and retired-counter totals match between sides in every
cell. This checkout's perf campaign uses Real16 and a store probe; it defines
no paged legacy cells.

Validation on aarch64 macOS: formatting; all-target/all-feature clippy with
`-D warnings`; **2022 legacy tests passed in each of debug and release**;
**750 core-library tests passed**; **178 Python script tests passed**; the
release game census passed and retained its original component counts and
charges. Generated-unit digests match without blessing. New witnesses take
under one second in debug and need no slow-tier entry. Both allocator models
are covered by the core unit tests; the Linux `malloc_usable_size` census path
is preserved, but no Linux allocator runtime measurement was made here.


## Paged proof table shrink (xj-to9.160, second mechanism)

After a paged bound/budget sweep, shrink a sparse hash table only when its
retained bucket count exceeds twice its length (with a 16-bucket floor) and
25% entry headroom fits in a table with half as many buckets. The latter
condition avoids same-size rebuilds at power-of-two boundaries. The five
families are checked independently. Five four-bit counters in one `u32` in the
cold source index impose 15 skipped sweeps after each rebuild. Since a sweep
evicts a sixteenth, another rebuild is amortized over roughly a resident set's
worth of evictions. Empty tables bypass the cooldown; clearing the map resets
it. The counters fit beside the existing `u32` free-node head, without widening
the allocation. This state holds no guest fact and has no validity clock.
The lookup, reservation, insertion and individual-removal paths are unchanged.
`shrink_to` handles the normal case. If tombstones reduce `capacity()` below
the target, it would skip shrinking despite retained backing; rebuild with
headroom in that case. Both maintenance helpers stay out of line and cold.

Rebuilding moves entries without changing their source slots, images or
registrations. The eviction already advances ProofMap; allocation maintenance
adds no guest-validity clock. Retained bucket counts reset only after the old
table allocation is dropped. `paged_capacity` then recomputes the full charge,
including unchanged vector capacity, and the total weight drops by the released
backing. Ordinary removal still charges all retained storage until a sweep.

The large-map witness uses the same real key/proof layouts, shared payloads,
128 groups and one 80-byte source at 64-byte strides as Proof image slots.
The peak case inserts 70000 proofs, removes the tail down to 45866, then bounds
the map at 45866: its sixteenth sweep leaves exactly 43000 proofs. All five
table families must then have the same buckets and charges as a fresh 43000
map. Node, key and free-slot vector capacities remain at their high-water marks.
The small witness checks source chains, group and overlapping-source removal,
weight after every insertion, and at least 16 sweeps between a table's rebuilds
across more than 300 steady sweeps. A colliding-key witness forces hidden
backing, checks the rebuild fallback, and releases an empty table during its
cooldown. Allocation-model witnesses cover both glibc and macOS bounds.


Release measurements on aarch64 macOS, Rust 1.98.1, against `9e85d671` use
seven fresh processes per side, alternating order. The temporary table probe
uses production release key/proof layouts and the fixture above; payloads are
shared so only retained backing is attributed. Charged hash storage:

- Fresh 43000: **410.100 -> 410.100 B/proof**.
- After 70000 peak and sweep to 43000: **818.557 -> 410.100 B/proof**.
- Peak followed by 100000 churn inserts, sampled at the last 43000-proof
  sweep: **818.557 -> 436.010 B/proof**.

The peak sweep releases **17563648 bytes (16.75 MiB)** of hash allocations.
Whole pooled charge drops **51500272 -> 33936624 bytes**; the high-water vectors
remain charged. The fresh pooled charge is unchanged at **25810160 bytes**,
including the packed cooldown word's owning allocation. After churn, the
granule population grows to about 65000 and requires 131072 buckets; the proof
and both image tables still use 65536. This explains the 6.3% difference from
the fresh map rather than discounting required capacity. Per-family lengths,
capacities, bucket counts, requests and charges are in
[the storage CSV](../../bench/history/xj-to9.160-table-shrink-storage.csv).

The peak sweep performs four table compactions. Its median cost changes from
**6328117 -> 14427128 host instructions**, **1.223 -> 2.499 ms**, an extra
8.10 million instructions / 1.28 ms. Then 100000 inserts at a bound of 45866
cause **34 sweeps**, about one per 2866 inserts, and **four further table
compactions**. Sweeps containing those compactions take **3.981 ms in total**
(including ordinary sweep work); all 34 sweeps take 29.652 ms versus 37.947 ms.
Their total instruction cost is **216212726 -> 220384448** (+1.9%); the complete
insert/sweep fixture is **412116055 -> 433273521** (+5.1%). The cooldown bounds
rebuild frequency, rather than eliminating the measured maintenance cost.
The fresh-start churn case also performs four compactions across 34 sweeps.
[The thrash CSV](../../bench/history/xj-to9.160-table-shrink-thrash.csv) records
both populations, counts and costs. Its `rehashes` column counts shrink
compactions, excluding hash-table growth or in-place insertion maintenance.

Direct insert and bulk-eviction probes remain within +0.04% in both fresh and
peak populations (insert -0.005% / +0.006%, eviction -0.257% / +0.032%). The
lookup fixture includes key construction and its caller: fresh +0.003%, peak
+0.306% with the denser, compacted table. These are separate operation probes,
not the paged-loop gate. All seven-process medians and operation counts are in
[the hot-path CSV](../../bench/history/xj-to9.160-table-shrink-hot-paths.csv).


The final release `machine32_loops` comparison covers **113 cells across all
13 paged paths**, with `--features test-hooks`: forced/background compilation,
CPL 3, Segmented, CR3 switching, V86 and V86 #GP. Seven fresh processes per
side alternate base/candidate order, three rounds per process (21 samples per
cell), with up to four processes at once and process-local host instruction
counters. ASLR is disabled through the performance campaign's `run_process`.
Each process uses 500000 iterations, or 50000 for V86 #GP. Guest instruction
and retired-counter totals match across every sample of both sides.

Every cell is below baseline: **-9.406% to -0.034456%**. The closest is
`register/machine-paged32`, **525.306 -> 525.125 host instructions/step**.
No cell needs a longer retry or a gate exception. The small steady fixtures
do not invoke capacity release, so their negative deltas include generated
code layout effects rather than a direct benefit of freeing tables. Per-cell
medians are in [the paged CSV](../../bench/history/xj-to9.160-table-shrink-paged.csv).
This checkout's performance campaign uses `real16_loops` and a store probe;
it defines no additional paged legacy cells.

Final validation uses the PATH toolchain with `RUSTC_WRAPPER=` because the
sandbox blocks Nix's cache lock. Builds use `CARGO_BUILD_JOBS=4`, nextest uses
six test threads. Formatting and all-target/all-feature clippy with warnings
denied pass. All **753 core-library tests**, **178 Python script tests**, and
**2028 legacy tests in each of debug and release** pass (existing ignored tests
remain ignored). The game census passes, including owned-allocation bounds;
both glibc and macOS allocation models pass in the core witnesses. The native
allocator census runs on macOS; no native Linux allocator measurement is
claimed. Generated-unit digests match unchanged, without blessing. New debug
witnesses finish in under 0.1 seconds and need no slow-tier entry.
