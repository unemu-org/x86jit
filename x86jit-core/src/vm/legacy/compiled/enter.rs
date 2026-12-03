//! Entry of a compiled Machine unit: the per-vCPU memo and its victim table,
//! the resolution of an empty slot, lift capture and tier-up requests.
use super::*;

/// Slots of the per-vCPU memo: a direct-mapped table keyed by the block a
/// proof or a link returned (decision-30 §6: no units lookup). A conflict
/// moves the evicted slot to the victim table (`save_victim`), from which
/// its block's next turn takes it back.
pub(super) const MEMO: usize = 256;

#[inline(always)]
pub(super) fn memo_index(ir: &Arc<IrBlock>) -> usize {
    let address = Arc::as_ptr(ir) as usize as u64;
    (address.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - MEMO.trailing_zeros())) as usize
}

/// The victim table (xj-to9.78): slots that memo conflicts evicted, kept for
/// their blocks. A working set wider than the memo would otherwise restart
/// every count a conflict evicts, and a block run fewer than T1 times between
/// two conflicts would never be compiled. A kept slot holds its block weakly,
/// as the memo does: a dropped proof leaves it dead, so the count still
/// restarts with a new proof (decision-27 §2.1 item 2, "stable").
/// `VICTIM_SETS` sets of `VICTIM_WAYS`, indexed by a hash of the block's
/// address independent of `memo_index`, so that the blocks that share a memo
/// slot spread over the sets.
///
/// Cost: 4,096 slots of at most 88 bytes, about 352 KiB per vCPU that
/// compiles, allocated at its first memo conflict and freed only when its
/// code lifetime changes (`State::begin_run`). The cache's byte accounting
/// does not count it. A kept slot of a dropped block is pruned when its set
/// is next scanned (`prune`); until then its weak reference keeps the
/// block's allocation, which the proof maps count as freed.
// Optimization row: victim table.
const VICTIM_SETS: usize = 512;
const VICTIM_WAYS: usize = 8;
const _: () = assert!(std::mem::size_of::<Option<Slot>>() <= 88);

#[inline(always)]
fn victim_set(ir: *const IrBlock) -> usize {
    let address = ir as usize as u64;
    let set = address.wrapping_mul(0xbf58_476d_1ce4_e5b9) >> (64 - VICTIM_SETS.trailing_zeros());
    set as usize * VICTIM_WAYS
}

/// What keeping a slot saves: nothing for a dead block's; little for one
/// with a unit, which a fresh slot finds again by one lookup (decision-32
/// Q7); its count, request or failure for one without, which a fresh slot
/// would restart.
fn victim_value(slot: &Slot) -> u32 {
    if slot.ir.strong_count() == 0 {
        0
    } else if slot.entry.is_some() {
        1
    } else {
        slot.hot.saturating_add(2)
    }
}

/// Drop the kept slots of dropped blocks in a set: their weak references
/// would keep the blocks' allocations, which the proof maps count as freed.
#[inline(always)]
fn prune(ways: &mut [Option<Slot>]) {
    for way in ways {
        if way.as_ref().is_some_and(|slot| slot.ir.strong_count() == 0) {
            *way = None;
        }
    }
}

/// Keep a slot a memo conflict evicts, over the way of its set that saves
/// the least, if it saves at least as much.
#[cold]
#[inline(never)]
pub(super) fn save_victim(victims: &mut Option<Box<[Option<Slot>]>>, slot: &mut Option<Slot>) {
    let value = victim_value(slot.as_ref().unwrap());
    if value == 0 {
        return;
    }
    let victims =
        victims.get_or_insert_with(|| (0..VICTIM_SETS * VICTIM_WAYS).map(|_| None).collect());
    let set = victim_set(slot.as_ref().unwrap().ir.as_ptr());
    let ways = &mut victims[set..set + VICTIM_WAYS];
    // One visit per way: a kept slot's value reads its block's reference
    // counts, and zero is a dropped block's (`prune`).
    let (mut way, mut least) = (0, u32::MAX);
    for (i, kept) in ways.iter_mut().enumerate() {
        let value = kept.as_ref().map_or(0, victim_value);
        if value == 0 {
            *kept = None;
        }
        if value < least {
            (way, least) = (i, value);
        }
    }
    if value >= least {
        ways[way] = slot.take();
    }
}

/// The slot a memo conflict kept for `ir`, taken out of the table.
#[inline(always)]
pub(super) fn take_victim(
    victims: &mut Option<Box<[Option<Slot>]>>,
    ir: &Arc<IrBlock>,
) -> Option<Slot> {
    let victims = victims.as_deref_mut()?;
    let set = victim_set(Arc::as_ptr(ir));
    let ways = &mut victims[set..set + VICTIM_WAYS];
    prune(ways);
    // A kept slot's weak reference keeps its block's allocation, so an equal
    // address is this very block, alive while `ir` holds it.
    ways.iter_mut()
        .find(|way| {
            way.as_ref()
                .is_some_and(|slot| std::ptr::eq(slot.ir.as_ptr(), Arc::as_ptr(ir)))
        })?
        .take()
}

/// The bytes a compiled unit of `ir` depends on: its bus span minus the live
/// fields it reads live (decision-27 §3.1), so a store absorbed by a field
/// keeps the unit.
pub(super) fn unit_sources(ir: &IrBlock, physical: u64) -> Vec<(u64, u32)> {
    let mut sources = vec![(physical, ir.guest_len)];
    for op in &ir.ops {
        if let IrOp::Legacy(crate::legacy::LegacyOp::LiveField { bus, bytes, .. }) = op {
            let (lo, hi) = (*bus, *bus + u64::from(*bytes));
            let mut index = 0;
            while index < sources.len() {
                let (start, len) = sources[index];
                let end = start + u64::from(len);
                if hi <= start || end <= lo {
                    index += 1;
                } else if start < lo {
                    sources[index].1 = (lo - start) as u32;
                    index += 1;
                    if hi < end {
                        sources.insert(index, (hi, (end - hi) as u32));
                        index += 1;
                    }
                } else if hi < end {
                    sources[index] = (hi, (end - hi) as u32);
                    index += 1;
                } else {
                    sources.remove(index);
                }
            }
        }
    }
    sources
}

/// Resolve an empty executable slot off the compiled turn's hot path.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn acquire_machine_entry<const ROUTED: bool, const ORDER: u8>(
    vm: &Vm,
    ir: &Arc<IrBlock>,
    cpu: &CpuState,
    context: MachineContext,
    model: MachineModelId,
    generation: crate::vm::invalidation::SourceGeneration,
    physical: Option<u64>,
    proofs: super::ProofImages<'_>,
    slot: &mut Slot,
    counters: &mut MachineJitCounters,
    direct_images: &mut Vec<(Arc<IrBlock>, Arc<crate::cache::MachineLiftImage>)>,
    #[cfg(any(test, feature = "test-hooks"))] census_row: &mut Option<u8>,
    #[cfg(any(test, feature = "test-hooks"))] cold_census: &mut Option<Box<ColdCensus>>,
    #[cfg(feature = "test-hooks")] churn_census: &mut Option<Box<crate::churn::ChurnCensus>>,
    epoch: u64,
    exit_word: &AtomicU64,
    #[cfg(any(test, feature = "test-hooks"))] census_key: Option<ColdKey>,
) -> Option<crate::CompiledPtr> {
    let mut source = || {
        let source = proofs.source(vm, cpu, context, ir, generation)?;
        if context.segment_class == crate::SegmentClass::Direct {
            if let Some(image) = &source.image {
                if !direct_images
                    .iter()
                    .any(|(known, _)| Arc::ptr_eq(known, ir))
                {
                    if direct_images.len() == 8 {
                        direct_images.remove(0);
                    }
                    direct_images.push((ir.clone(), image.clone()));
                }
            }
        }
        Some(source)
    };
    // Decision-32 Q7: a fresh slot (a new lift of a block, after a
    // relift that a CR3 load forced, or a memo conflict) looks the
    // shared map up once, so a unit another lift, address space
    // or vCPU published is entered at once.
    let found = if slot.looked {
        None
    } else {
        slot.looked = true;
        if physical.is_some_and(|physical| {
            vm.cache
                .machine_key_present(&machine_key(ir, physical, context, cpu, model))
        }) {
            fresh_lookup(
                vm,
                ir,
                physical,
                context,
                cpu,
                model,
                generation,
                source().as_ref(),
            )
        } else {
            None
        }
    };
    let ready = match slot.request {
        _ if found.is_some() => true,
        Request::None => {
            slot.hot += 1;
            vm.machine_jit != MachineJitMode::Off || slot.hot >= vm.tier_up_after.unwrap_or(1)
        }
        // Look again after a publication, and retry a request
        // that was refused or rejected every threshold's turns.
        Request::Waiting(seen) => {
            slot.hot += 1;
            vm.cache.machine_published() != seen || slot.hot >= vm.tier_up_after.unwrap_or(1)
        }
        Request::Failed => false,
    };
    if !ready {
        let reason = match slot.request {
            Request::None if slot.busy => NO_UNIT_BUSY,
            Request::None => NO_UNIT_COLD,
            // A retry the backend refused: nothing is in flight.
            Request::Waiting(_) if slot.busy => NO_UNIT_BUSY,
            Request::Waiting(_) => usize::from(slot.held),
            Request::Failed => NO_UNIT_FAILED,
        };
        tally_no_unit!(counters, census_row, reason);
        #[cfg(any(test, feature = "test-hooks"))]
        if let (Some(key), Some(cold)) = (census_key, cold_census.as_deref_mut()) {
            let stats = cold.keys.entry(key).or_default();
            stats.max_hot = stats.max_hot.max(slot.hot);
            if reason == NO_UNIT_COLD {
                stats.cold_turns += 1;
                cold.pending = Some(key);
            }
        }
        return None;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    if let (Some(key), Some(cold)) = (census_key, cold_census.as_deref_mut()) {
        let stats = cold.keys.entry(key).or_default();
        stats.max_hot = stats.max_hot.max(slot.hot);
        stats.reached = true;
    }
    let physical = physical?;
    let (found, compiled) = if let Some(found) = found {
        (found, false)
    } else {
        let key = machine_key(ir, physical, context, cpu, model);
        // `tier_up` names the unit by it (decision-35 §5); Flat32's
        // key leaves it out, as its class implies a zero base.
        debug_assert_eq!(
            key.code_segment.0,
            cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize].base
        );
        let config = crate::jit_abi::machine::access_config(
            crate::legacy::physical_mask(context.generation),
            ROUTED,
            ORDER,
        ) | if cpu.legacy.a20_enabled != 0 {
            crate::jit_abi::machine::CONFIG_A20_ENABLED
        } else {
            0
        };
        let Some(unit) = tier_up(
            vm,
            ir,
            key,
            physical,
            generation,
            config,
            source().as_ref(),
            slot,
            exit_word,
        ) else {
            let reason = match slot.request {
                Request::Failed => NO_UNIT_FAILED,
                Request::Waiting(_) if !slot.busy => usize::from(slot.held),
                Request::Waiting(_) | Request::None => NO_UNIT_BUSY,
            };
            tally_no_unit!(counters, census_row, reason);
            return None;
        };
        unit
    };
    counters.compiled += u64::from(compiled);
    slot.entry = Some((found, epoch));
    slot.bus = physical;
    #[cfg(feature = "test-hooks")]
    if let Some(churn) = churn_census.as_deref_mut() {
        churn.adopted(machine_key(ir, physical, context, cpu, model));
    }
    if slot.delay != 0 {
        tally_no_unit!(counters, census_row, NO_UNIT_DELAYED);
        return None;
    }
    Some(found)
}

/// Keep only bytes read inside the validated lift window, under that proof's
/// generation. A later request may consume them; a later lift may compare them.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(in crate::vm::legacy) fn capture_lift(
    vm: &Vm,
    cpu: &CpuState,
    context: MachineContext,
    model: MachineModelId,
    ir: &Arc<IrBlock>,
    physical: u64,
    generation: crate::vm::invalidation::SourceGeneration,
    bytes: Vec<u8>,
) -> Option<Arc<crate::cache::MachineLiftImage>> {
    if !capture_admitted(cpu, context, ir) {
        return None;
    }
    let key = machine_key(ir, physical, context, cpu, model);
    vm.cache.machine_lift_image(key, generation, bytes)
}

#[cold]
pub(in crate::vm::legacy) fn captures(vm: &Vm) -> bool {
    let _outside = crate::memory::admission::outside();
    compiles(vm) && !matches!(vm.machine_jit, MachineJitMode::Scripted(_))
}

/// The lift's read buffer is retained only for runs and contexts that compile.
pub(in crate::vm::legacy) fn capture_context(enabled: bool, context: MachineContext) -> bool {
    enabled
        && context.generation == crate::CpuGeneration::I386
        && matches!(context.cpl, 0 | 3)
        && (context.segment_class != crate::SegmentClass::Checked
            || !context.paging_enabled
            || context.regime == crate::MachineRegime::Virtual8086)
}

#[cold]
pub(in crate::vm::legacy) fn capture_admitted(
    cpu: &CpuState,
    context: MachineContext,
    ir: &IrBlock,
) -> bool {
    if context.paging_enabled && !checked_page(cpu, ir) {
        return false;
    }
    match context.segment_class {
        crate::SegmentClass::Direct => machine_jit::direct_block(ir),
        crate::SegmentClass::Checked => checked_page(cpu, ir) && machine_jit::checked_block(ir),
        crate::SegmentClass::Segmented => {
            checked_page(cpu, ir)
                && (machine_jit::segmented_block(ir) || machine_jit::string_singleton(ir))
        }
        crate::SegmentClass::Flat32 => {
            matches!(BlockWalk::for_flat32(ir), BlockWalk::Direct)
                || machine_jit::system_singleton(ir)
                || machine_jit::string_singleton(ir)
        }
    }
}

// Demotion gates new compilation. A retained unit can be revalidated under
// its fresh source proof, without extending any value's hot-path lifetime.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn demoted_unit_available(
    vm: &Vm,
    ir: &Arc<IrBlock>,
    physical: Option<u64>,
    context: MachineContext,
    cpu: &CpuState,
    model: MachineModelId,
    generation: crate::vm::invalidation::SourceGeneration,
    proofs: super::ProofImages<'_>,
    participant: &mut crate::code_lifetime::ExecutionParticipant,
) -> bool {
    if !physical.is_some_and(|bus| {
        vm.cache
            .machine_key_present(&machine_key(ir, bus, context, cpu, model))
    }) {
        return false;
    }
    let _guard = participant.enter();
    let source = proofs.source(vm, cpu, context, ir, generation);
    fresh_lookup(
        vm,
        ir,
        physical,
        context,
        cpu,
        model,
        generation,
        source.as_ref(),
    )
    .is_some()
}

/// Decision-32 Q7: the shared unit of a block's key, looked up once when a
/// vCPU first meets that lift.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn fresh_lookup(
    vm: &Vm,
    ir: &Arc<IrBlock>,
    physical: Option<u64>,
    context: MachineContext,
    cpu: &CpuState,
    model: MachineModelId,
    generation: crate::vm::invalidation::SourceGeneration,
    source: Option<&super::MachineSource>,
) -> Option<crate::CompiledPtr> {
    let source = source?;
    let key = machine_key(ir, physical?, context, cpu, model);
    let image = source.image.as_ref();
    vm.cache
        .revalidate_machine_unit(&key, generation, ir, image, |sources| {
            for &(start, len) in sources {
                vm.mem.mark_code_sources(start, len);
            }
        })
}

/// Find or start this block's shared unit (decision-30 §2). A published unit
/// is returned, with whether this call compiled it; otherwise a request is
/// made: to the background worker in production with background tier-up,
/// else a synchronous compile on this vCPU, published at once. That is the
/// Forced and Delayed test modes (decision-29 §9) and, at T1, production
/// with background tier-up off (decision-37 A1), whose publication then
/// lands at the same retired count in every run of one vCPU.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn tier_up(
    vm: &Vm,
    ir: &Arc<IrBlock>,
    key: crate::cache::MachineBlockKey,
    physical: u64,
    generation: crate::vm::invalidation::SourceGeneration,
    config: u64,
    source: Option<&super::MachineSource>,
    slot: &mut Slot,
    exit_word: &AtomicU64,
) -> Option<(crate::CompiledPtr, bool)> {
    let seen = vm.cache.machine_published();
    if let Some(image) = source.and_then(|source| source.image.as_ref()) {
        debug_assert_eq!(image.key, key, "a lifted proof must retain its request key");
    }
    let Some(source) = source else {
        // A failed source barrier permits this snapshot only in the interpreter.
        // It owns no published proof and cannot request or take a shared unit.
        #[cfg(feature = "test-hooks")]
        crate::churn::diagnostic("image/request", "no-record");
        slot.hot = 0;
        slot.request = Request::Waiting(seen);
        slot.busy = false;
        slot.held = NO_UNIT_RACED as u8;
        return None;
    };
    let image = source.image.as_ref();
    if let Some(entry) = vm
        .cache
        .machine_unit_from_proof(&key, generation, image.map(Arc::as_ref))
    {
        return Some((entry, false));
    }
    let mark = |sp: &[(u64, u32)]| {
        for &(start, len) in sp {
            vm.mem.mark_code_sources(start, len);
        }
    };
    let sources = unit_sources(ir, physical);
    // A unit whose sources leave out a byte reads that field live.
    let live_ir = (sources != [(physical, ir.guest_len)]).then_some(ir);
    let claimed =
        vm.cache
            .begin_machine_tier_up(key, generation, sources.clone(), image, live_ir, mark);
    let id = match claimed {
        Ok(id) => id,
        Err(why) => {
            #[cfg(feature = "test-hooks")]
            if crate::churn::on() {
                crate::churn::note(crate::churn::Event::NotRequested);
            }
            // In flight elsewhere, suppressed, or a code write moved the
            // generation: look again after the next publication.
            slot.hot = 0;
            slot.request = Request::Waiting(seen);
            // Whatever refused an earlier request, this claim names why.
            slot.busy = false;
            slot.held = match why {
                crate::cache::Unclaimed::InFlight => NO_UNIT_AWAITING,
                crate::cache::Unclaimed::Suppressed => NO_UNIT_SUPPRESSED,
                crate::cache::Unclaimed::Generation => NO_UNIT_RACED,
            } as u8;
            return None;
        }
    };
    let guest = crate::GuestUnit::machine(ir, key.code_segment.0, physical);
    let _outside = crate::memory::admission::outside();
    if vm.machine_jit == MachineJitMode::Off && vm.tier_up_background {
        let request = crate::TierUpRequest {
            machine_config: Some(config),
            precise_split_stores: vm.precise_split_stores,
            mxcsr_mode: key.mxcsr_mode,
            pc: physical,
            unit: crate::TierUpUnit::Block(ir.clone()),
            consistency: vm.consistency,
            mmio: None,
            guest_base: vm.mem.guest_base(),
            spans: sources.clone(),
            epoch: id,
            guest,
        };
        match vm.backend.tier_up_async(request) {
            crate::TierUpSubmit::Queued => {
                #[cfg(feature = "test-hooks")]
                if crate::churn::on() {
                    crate::churn::note(crate::churn::Event::Requested);
                }
                vm.cache.record_tier_bg_submitted();
                slot.busy = false;
                slot.hot = 0;
                slot.request = Request::Waiting(seen);
                slot.held = NO_UNIT_AWAITING as u8;
            }
            crate::TierUpSubmit::Busy => {
                #[cfg(feature = "test-hooks")]
                if crate::churn::on() {
                    crate::churn::note(crate::churn::Event::Busy);
                }
                vm.cache.machine_request(id);
                vm.cache.abandon_machine_tier_up(key, &vm.mem);
                slot.busy = true;
                slot.hot = 0;
            }
            crate::TierUpSubmit::Unsupported => {
                vm.cache.machine_request(id);
                vm.cache.abandon_machine_tier_up(key, &vm.mem);
                slot.request = Request::Failed;
            }
        }
        return None;
    }
    #[cfg(feature = "test-hooks")]
    if crate::churn::on() {
        crate::churn::note(crate::churn::Event::Requested);
    }
    let compiled = vm
        .backend
        .materialize_machine(ir, vm.consistency, config, guest);
    vm.cache.machine_request(id);
    vm.handle_smc(exit_word);
    let Some(entry) = compiled else {
        vm.cache.abandon_machine_tier_up(key, &vm.mem);
        slot.request = Request::Failed;
        return None;
    };
    let block = crate::CachedBlock::Compiled { entry };
    #[cfg(feature = "test-hooks")]
    let _scope = crate::churn::Scope::enter("foreground/per-unit");
    if vm.cache.publish_machine(key, block.clone(), None, id, mark) {
        Some((entry, true))
    } else {
        vm.cache.release_source_tags(&vm.mem, &sources);
        super::super::discard_materialized(vm, &block);
        slot.hot = 0;
        slot.request = Request::Waiting(seen);
        slot.held = NO_UNIT_AWAITING as u8;
        None
    }
}
