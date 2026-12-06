//! The compiled Machine chain loop: its edges and their test hooks, link-slot
//! fills, the string edges, and the DEFER results of chained blocks.
use super::*;

/// Whether compiled Machine blocks chain (decision-31 §8: the test-only
/// chain-off switch, `Vm::set_machine_chains_for_test`).
#[inline(always)]
pub(super) fn chains(vm: &Vm) -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    return !vm.machine_chain_off;
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        let _ = vm;
        true
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    // (edges to pass first, the action, the retired count it was raised at).
    static EDGE_HOOK: std::cell::Cell<(u64, Option<ChainEdgeAction>, Option<u64>)> =
        const { std::cell::Cell::new((0, None, None)) };
}

impl Vcpu {
    /// Test-only (decision-31 §8): raise `action` on this thread at the
    /// `edge`-th chain edge from now (0: the next one), once.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn raise_at_chain_edge_for_test(edge: u64, action: ChainEdgeAction) {
        EDGE_HOOK.with(|hook| hook.set((edge, Some(action), None)));
    }

    /// Test-only: the retired-instruction count at which the action of
    /// [`Self::raise_at_chain_edge_for_test`] was raised, if it was.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn chain_edge_raised_at_for_test() -> Option<u64> {
        EDGE_HOOK.with(|hook| hook.get().2)
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
pub(super) fn edge_hook(vm: &Vm, exit_word: &AtomicU64, retired: u64) {
    EDGE_HOOK.with(|hook| {
        if hook.get().1.is_some() {
            active_edge_hook(vm, exit_word, retired, hook);
        }
    });
}

#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
fn active_edge_hook(
    vm: &Vm,
    exit_word: &AtomicU64,
    retired: u64,
    hook: &std::cell::Cell<(u64, Option<ChainEdgeAction>, Option<u64>)>,
) {
    let (edge, action, raised) = hook.get();
    let Some(action) = action else {
        return;
    };
    if edge != 0 {
        hook.set((edge - 1, Some(action), raised));
        return;
    }
    match action {
        ChainEdgeAction::ExitRequest => {
            exit_word.fetch_or(crate::vm::EXIT_REQUESTED, Ordering::Release);
        }
        ChainEdgeAction::NmiEdge => {
            exit_word.fetch_or(crate::vm::NMI_EDGE, Ordering::Release);
        }
        ChainEdgeAction::CodeWrite(address) => vm.mem.note_write(address, 1),
        ChainEdgeAction::Retire => vm
            .cache
            .code_lifetime()
            .on(crate::vm::invalidation::Event::UnitRetire),
        ChainEdgeAction::CodeSpaceExhausted => {
            exit_word.fetch_or(crate::vm::CODE_SPACE_EXHAUSTED, Ordering::Release);
        }
    }
    hook.set((0, None, Some(retired)));
}

#[inline(always)]
pub(super) fn census(counters: &mut MachineJitCounters, reason: usize) {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        counters.chain_ends[reason] += 1;
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    let _ = (counters, reason);
}

pub(super) use crate::vm::legacy::shape::edge_key;

/// Decision-32, proposed amendment of 2026-12-01: only the unequal-edge
/// arm probes the vCPU's reconciled fetch TLB. Compiled helpers never refill
/// it. Every descriptor was filled at an entry satisfying `paged_entry`,
/// including its single-page condition. Require a previously fetched entry
/// before checking rights, so even a refused edge changes no TLB marker.
#[cold]
#[inline(never)]
pub(super) fn paged_chain_target(
    cpu: &CpuState,
    paging: Option<&super::paging::State>,
    target_edge: u64,
    chain_edge: u64,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
    #[cfg(any(test, feature = "test-hooks"))] budget_fits: bool,
) -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if vm.machine_page_chain_off {
        return false;
    }
    const FLAGS: u64 = (1 << 14) - 1;
    const PAGE: u64 = 0xf_ffff << 14;
    if target_edge & STRING_EDGE != 0
        || target_edge & FLAGS != chain_edge & FLAGS
        || chain_edge & (1 << 11) == 0
        || target_edge & PAGE == chain_edge & PAGE
    {
        return false;
    }
    let Some(paging) = paging else { return false };
    let linear = ((target_edge >> 14) as u32 & 0xf_ffff) << 12;
    let mut tlb = paging.tlb.borrow_mut();
    if crate::interp::legacy::paging::fetched_bus(cpu, &tlb, linear).is_none() {
        return false;
    }
    let Some(physical) = tlb.fetch_hit(cpu, linear) else {
        return false;
    };
    let bus = crate::legacy::physical_span(cpu, u32::MAX, u64::from(physical), 1).0;
    let matches = bus >> 12 == target_edge >> 34;
    #[cfg(any(test, feature = "test-hooks"))]
    if matches && budget_fits {
        counters.cross_page_follows += 1;
    }
    matches
}

/// Publish a `RET_LINK`'s slot with the unit this turn enters (decision-31
/// §2.4): a descriptor, stored with Release under the lifetime's lock only
/// while `fill.epoch` is current and `entry` live, so a slot that a
/// retirement cleared is never refilled with a dead entry. `ir` is the block
/// the turn resolved and `key` its unit's; the descriptor is made from the
/// unit's record, and one that reads a field live gives the target its own
/// block (`MachineUnit::target_ir`).
#[cold]
#[inline(never)]
pub(super) fn fill_slot(
    vm: &Vm,
    fill: Fill,
    entry: crate::CompiledPtr,
    key: &crate::cache::MachineBlockKey,
    ir: &Arc<IrBlock>,
    linear: u64,
) {
    #[cfg(debug_assertions)]
    vm.mem
        .assert_code_covered(key.physical_pc, key.physical_pc + u64::from(ir.guest_len));
    let edge = crate::code_lifetime::MachineEdge {
        #[cfg(debug_assertions)]
        source_bytes: (0..u64::from(ir.guest_len))
            .map(|offset| {
                let bus = key.physical_pc + offset;
                let mut byte = [0];
                debug_assert!(vm.mem.read_bytes(bus, &mut byte).is_ok());
                (bus, byte[0])
            })
            .collect(),
        flags: fill.flags,
        code_segment: (
            fill.code_segment.base,
            fill.code_segment.limit,
            fill.code_segment.attributes,
        ),
        mxcsr_mode: 0,
        edge: edge_key(fill.flags, linear, key.physical_pc)
            | if machine_jit::string_singleton(ir) {
                STRING_EDGE
            } else {
                0
            },
    };
    // SAFETY: the slot is live whenever `fill.epoch` is current. Its unit ran
    // under a guard of that epoch, and releasing the unit needs its retirement,
    // which advances the epoch.
    let _ = unsafe {
        vm.cache
            .publish_machine_target_if_current(fill.epoch, key, entry, ir, edge, fill.slot)
    };
}

/// Decision-34 §7 (J5a note 8): whether the rest of a chained Segmented
/// block's IR, from its deferred instruction `c` on, holds a segment proof
/// the live cache no longer gives. The slot's IR was lifted under the caches
/// of the turn that filled it, and what its lift bakes of them is exactly its
/// `SegmentedAddress` proofs (`flat32::specialize_segments`): an unpaged
/// lift's of every segment, a paged lift's of CS and SS
/// (`paging::State::baked`), none of a segment an earlier instruction of
/// the block reloads. CS cannot change in a chain and the key flags are the
/// edge's. Walking an IR whose remaining proofs equal the live ones is
/// equivalent to walking the IR a resolve would lift now.
#[cold]
#[inline(never)]
pub(super) fn stale_proofs(cpu: &CpuState, ir: &IrBlock, c: u64) -> bool {
    ir.ops[machine_jit::instruction_op(ir, c)..]
        .iter()
        .any(|op| match *op {
            IrOp::Legacy(crate::legacy::LegacyOp::SegmentedAddress {
                segment,
                access,
                proof,
                ..
            }) => {
                proof
                    != crate::legacy::SegmentAccessProof::new(
                        cpu.legacy.segments[segment as usize],
                        access,
                    )
            }
            _ => false,
        })
}

/// `ir` with each segment proof the live cache's: what a chained DEFER walks
/// when the turn may not end at it. An operand whose segment an earlier
/// instruction of the block loads holds no proof (`specialize_segments`).
#[cold]
#[inline(never)]
pub(super) fn live_proofs(cpu: &CpuState, ir: &IrBlock) -> IrBlock {
    let mut ir = ir.clone();
    for op in &mut ir.ops {
        if let IrOp::Legacy(crate::legacy::LegacyOp::SegmentedAddress {
            segment,
            access,
            proof,
            ..
        }) = op
        {
            *proof = crate::legacy::SegmentAccessProof::new(
                cpu.legacy.segments[*segment as usize],
                *access,
            );
        }
    }
    ir
}

// Probe unequal edges after the equal-edge loop returns, so its current
// target and prefix need not stay live across a probe inside that loop.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_machine_chain<'g>(
    cpu: &mut CpuState,
    ctx: &mut MemCtx,
    ir: &IrBlock,
    guard: &'g crate::code_lifetime::ExecutionGuard<'_>,
    lifetime: &crate::code_lifetime::CodeLifetime,
    exit_word: &AtomicU64,
    remaining: u64,
    chain_flags: u32,
    chain_edge: u64,
    paging: Option<&super::paging::State>,
    chained: &mut u64,
    hook: Option<&crate::vm::device::InBlock>,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] retired: u64,
) -> (u64, Option<&'g MachineTarget>, u64) {
    #[cfg(debug_assertions)]
    // SAFETY: ret_stack names the run's retained MachineTlb for this chain.
    let _tlb_guard = unsafe { &*(ctx.ret_stack as *const crate::jit_abi::machine::MachineTlb) }
        .assert_tlb_unchanged();
    let mut start: Option<&MachineTarget> = None;
    let mut prefix = 0;
    loop {
        let first = start.map_or(ir, |t| &**t.ir());
        let (code, last, local) = run_machine_chain_segment(
            cpu,
            ctx,
            first,
            guard,
            lifetime,
            exit_word,
            remaining - prefix,
            chain_edge,
            chained,
            hook,
            #[cfg(any(test, feature = "test-hooks"))]
            counters,
            #[cfg(any(test, feature = "test-hooks"))]
            vm,
            #[cfg(any(test, feature = "test-hooks"))]
            {
                retired + prefix
            },
        );
        assert!(
            code != INVALID_SEGMENT_RETURN,
            "invalid compiled Machine return code"
        );
        prefix += local;
        let cur = last.or(start);
        if code != UNEQUAL_EDGE {
            return (code, cur, prefix);
        }
        let code = RET_CHAIN;
        // SAFETY: the segment loaded this descriptor under the same guard;
        // `ctx` is per-vCPU and unchanged since that segment returned.
        let t = unsafe { &*(ctx.next_entry as *const MachineTarget) };
        let completed = cur.map_or(u64::from(ir.icount), |t| u64::from(t.icount));
        let done = prefix + completed;
        let fits = remaining - done >= u64::from(t.icount);
        let matched = paged_chain_target(
            cpu,
            paging,
            t.edge,
            chain_edge,
            #[cfg(any(test, feature = "test-hooks"))]
            vm,
            #[cfg(any(test, feature = "test-hooks"))]
            counters,
            #[cfg(any(test, feature = "test-hooks"))]
            fits,
        );
        if !matched || !fits {
            if t.edge & STRING_EDGE != 0 {
                return string_edge(
                    cpu,
                    ctx,
                    u64::from(ir.icount),
                    guard.epoch(),
                    lifetime,
                    exit_word,
                    remaining,
                    chain_flags,
                    chain_edge,
                    paging,
                    chained,
                    cur,
                    prefix,
                    t,
                    #[cfg(any(test, feature = "test-hooks"))]
                    counters,
                    #[cfg(any(test, feature = "test-hooks"))]
                    vm,
                    #[cfg(any(test, feature = "test-hooks"))]
                    retired,
                );
            }
            let reason = if matched {
                CHAIN_END_BUDGET
            } else if t.flags != chain_flags {
                CHAIN_END_FLAGS
            } else {
                CHAIN_END_PAGE
            };
            #[cfg(any(test, feature = "test-hooks"))]
            census(counters, reason);
            #[cfg(not(any(test, feature = "test-hooks")))]
            let _ = reason;
            return (code, cur, prefix);
        }
        debug_assert_eq!(cpu.rip, t.ir().guest_start, "a chained block's entry");
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.continues += 1;
            counters.compiled_retired += completed;
            counters.entries += 1;
            counters.chained += 1;
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::ChainSlots);
            counters.chained_loads +=
                machine_jit::continuing_loads(cur.map_or(ir, |t| &**t.ir()), completed);
        }
        if let Some(hook) = hook {
            hook.advance(t.ir(), completed);
        }
        *chained += 1;
        prefix = done;
        start = Some(t);
        ctx.machine_ordinal = 0;
        debug_assert!(
            !machine_jit::string_singleton(t.ir()),
            "a chain entered a string singleton"
        );
        // SAFETY: the segment validated the word and epoch, the cold probe
        // validated this fetch, and the same guard still pins the entry.
        let code = unsafe { crate::jit_abi::call_block_in_mode(t.entry, cpu, ctx) };
        #[cfg(debug_assertions)]
        if code == RET_MACHINE_DEFER {
            t.assert_sources(ctx);
        }
        if code != RET_CHAIN {
            return (code, start, prefix);
        }
    }
}

// Image ownership and request arguments never enter this loop's register set.
// The caller's guard pins every descriptor and unit until it clones the last IR.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_machine_chain_segment<'g>(
    cpu: &mut CpuState,
    ctx: &mut MemCtx,
    ir: &IrBlock,
    guard: &'g crate::code_lifetime::ExecutionGuard<'_>,
    lifetime: &crate::code_lifetime::CodeLifetime,
    exit_word: &AtomicU64,
    remaining: u64,
    chain_edge: u64,
    chained: &mut u64,
    hook: Option<&crate::vm::device::InBlock>,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] retired: u64,
) -> (u64, Option<&'g MachineTarget>, u64) {
    let epoch = guard.epoch();
    let n = u64::from(ir.icount);
    let mut cur: Option<&MachineTarget> = None;
    let mut prefix = 0;
    let mut code = RET_CHAIN;
    loop {
        let completed = cur.map_or(n, |t| u64::from(t.icount));
        #[cfg(debug_assertions)]
        machine_jit::assert_canonical_loads(cpu, cur.map_or(ir, |t| &**t.ir()), completed);
        debug_assert!(
            static_successor(cur.map_or(ir, |t| &**t.ir()), cpu.rip),
            "a chained block completed at {:#x}, no successor of its block",
            cpu.rip
        );
        // SAFETY: a filled Machine slot holds a `MachineTarget`,
        // published with Release and loaded with acquire; this vCPU
        // has participated in `epoch` since before that load, so the
        // descriptor is not reclaimed until the guard drops.
        let t = unsafe { &*(ctx.next_entry as *const MachineTarget) };
        let done = prefix + completed;
        #[cfg(any(test, feature = "test-hooks"))]
        edge_hook(vm, exit_word, retired + done);
        // §4.3 the dispatch word, §5 the epoch, §2.5 the flags, §4.1
        // the budget (E4 at every chained entry).
        let end = if exit_word.load(Ordering::Relaxed) != 0 {
            Some(CHAIN_END_WORD)
        } else if lifetime.epoch() != epoch {
            Some(CHAIN_END_EPOCH)
        } else if t.edge != chain_edge {
            return (UNEQUAL_EDGE, cur, prefix);
        } else if remaining - done < u64::from(t.icount) {
            Some(CHAIN_END_BUDGET)
        } else {
            None
        };
        if let Some(reason) = end {
            // A completion of `cur`, at RIP = t's start.
            #[cfg(any(test, feature = "test-hooks"))]
            census(counters, reason);
            #[cfg(not(any(test, feature = "test-hooks")))]
            let _ = reason;
            break;
        }
        debug_assert_eq!(cpu.rip, t.ir().guest_start, "a chained block's entry");
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.continues += 1;
            counters.compiled_retired += completed;
            counters.entries += 1;
            counters.chained += 1;
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::ChainSlots);
            counters.chained_loads +=
                machine_jit::continuing_loads(cur.map_or(ir, |t| &**t.ir()), completed);
        }
        // §4.4: the in-block device hook follows the running block.
        if let Some(hook) = hook {
            hook.advance(t.ir(), completed);
        }
        *chained += 1;
        prefix = done;
        cur = Some(t);
        ctx.machine_ordinal = 0;
        debug_assert!(
            !machine_jit::string_singleton(t.ir()),
            "a chain entered a string singleton"
        );
        // SAFETY: published only while live (`fill_slot`), and its
        // retirement would have advanced the epoch the edge tested,
        // which the guard pins against reclamation.
        code = unsafe { crate::jit_abi::call_block_in_mode(t.entry, cpu, ctx) };
        #[cfg(debug_assertions)]
        if code == RET_MACHINE_DEFER {
            t.assert_sources(ctx);
        }
        if code != RET_CHAIN {
            if code == UNEQUAL_EDGE {
                return (INVALID_SEGMENT_RETURN, cur, prefix);
            }
            break;
        }
    }
    (code, cur, prefix)
}

// A cold caller already running the string dispatcher encountered another
// string target in the plain loop. Return its untouched edge to that caller.
const RET_STRING_EDGE: u64 = u64::MAX - 2;

// Keep cold Rust accounting behind the same non-unwinding boundary as native
// helper calls, preserving the ordinary chain's and entry's unwind properties.
#[inline(always)]
fn native_string_boundary<F: FnOnce() -> R, R>(body: F) -> R {
    #[cold]
    #[inline(never)]
    unsafe extern "C" fn invoke<F: FnOnce() -> R, R>(opaque: *mut u8) {
        // SAFETY: the initialized payload is exclusive and live for this call.
        let payload =
            unsafe { &mut *opaque.cast::<(std::mem::MaybeUninit<F>, std::mem::MaybeUninit<R>)>() };
        // SAFETY: this thunk consumes the initialized closure exactly once.
        let body = unsafe { payload.0.as_ptr().read() };
        payload.1.write(body());
    }
    let mut payload = (
        std::mem::MaybeUninit::new(body),
        std::mem::MaybeUninit::<R>::uninit(),
    );
    // SAFETY: invoke consumes F and initializes R before returning. Its C
    // boundary cannot unwind past the payload, whose moved F is never dropped twice.
    unsafe {
        invoke::<F, R>(std::ptr::from_mut(&mut payload).cast());
        payload.1.assume_init()
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn string_edge<'g>(
    cpu: &mut CpuState,
    ctx: &mut MemCtx,
    n: u64,
    epoch: u64,
    lifetime: &crate::code_lifetime::CodeLifetime,
    exit_word: &AtomicU64,
    remaining: u64,
    chain_flags: u32,
    chain_edge: u64,
    paging: Option<&super::paging::State>,
    chained: &mut u64,
    cur: Option<&'g MachineTarget>,
    prefix: u64,
    target: &'g MachineTarget,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] retired: u64,
) -> (u64, Option<&'g MachineTarget>, u64) {
    native_string_boundary(|| {
        // SAFETY: the compiling run retains this vCPU's view.
        let view = ctx.ret_stack as *mut crate::jit_abi::machine::MachineTlb;
        if unsafe { (*compiled_string_state(view)).active } {
            return (RET_STRING_EDGE, cur, prefix);
        }
        let completed = cur.map_or(n, |t| u64::from(t.icount));
        let done = prefix + completed;
        if let Some(reason) = string_edge_end(
            cpu,
            target,
            lifetime,
            epoch,
            exit_word,
            remaining - done,
            chain_flags,
            chain_edge,
            paging,
            #[cfg(any(test, feature = "test-hooks"))]
            vm,
            #[cfg(any(test, feature = "test-hooks"))]
            counters,
        ) {
            #[cfg(any(test, feature = "test-hooks"))]
            census(counters, reason);
            #[cfg(not(any(test, feature = "test-hooks")))]
            let _ = reason;
            return (RET_CHAIN, cur, prefix);
        }
        // A separate announcement keeps the plain loop's guard and its initial
        // IR pointer out of the loop's live register set.
        // SAFETY: this vCPU's view is retained by the run.
        let domain = unsafe {
            (*compiled_string_state(view))
                .lifetime
                .as_ref()
                .unwrap()
                .clone()
        };
        let mut participant = domain.participant();
        let guard = participant.enter();
        if guard.epoch() != epoch {
            return (RET_CHAIN, cur, prefix);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.continues += 1;
            counters.compiled_retired += completed;
        }
        let (code, last, prefix) = crate::vm::device::with_in_block(|hook| {
            if let Some(hook) = hook {
                hook.advance(target.ir(), completed);
            }
            run_string_units(
                cpu,
                ctx,
                &guard,
                lifetime,
                exit_word,
                remaining,
                chain_flags,
                chain_edge,
                paging,
                chained,
                hook,
                done,
                done,
                target,
                #[cfg(any(test, feature = "test-hooks"))]
                counters,
                #[cfg(any(test, feature = "test-hooks"))]
                vm,
                #[cfg(any(test, feature = "test-hooks"))]
                retired,
            )
        });
        // SAFETY: the caller's original epoch announcement remains active until
        // it clones this descriptor's IR. It pins every unit the cold guard used.
        (
            code,
            last.map(|t| unsafe { &*(t as *const MachineTarget) }),
            prefix,
        )
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn string_edge_end(
    cpu: &CpuState,
    target: &MachineTarget,
    lifetime: &crate::code_lifetime::CodeLifetime,
    epoch: u64,
    word: &AtomicU64,
    remaining: u64,
    flags: u32,
    edge: u64,
    paging: Option<&super::paging::State>,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
) -> Option<usize> {
    if word.load(Ordering::Relaxed) != 0 {
        Some(CHAIN_END_WORD)
    } else if lifetime.epoch() != epoch {
        Some(CHAIN_END_EPOCH)
    } else if target.edge & !STRING_EDGE != edge
        && !paged_chain_target(
            cpu,
            paging,
            target.edge & !STRING_EDGE,
            edge,
            #[cfg(any(test, feature = "test-hooks"))]
            vm,
            #[cfg(any(test, feature = "test-hooks"))]
            counters,
            #[cfg(any(test, feature = "test-hooks"))]
            {
                remaining >= u64::from(target.icount)
            },
        )
    {
        Some(if target.flags != flags {
            CHAIN_END_FLAGS
        } else {
            CHAIN_END_PAGE
        })
    } else if remaining < u64::from(target.icount) {
        Some(CHAIN_END_BUDGET)
    } else {
        None
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_string_units<'g>(
    cpu: &mut CpuState,
    ctx: &mut MemCtx,
    guard: &'g crate::code_lifetime::ExecutionGuard<'_>,
    lifetime: &crate::code_lifetime::CodeLifetime,
    exit_word: &AtomicU64,
    remaining: u64,
    flags: u32,
    edge: u64,
    paging: Option<&super::paging::State>,
    chained: &mut u64,
    hook: Option<&crate::vm::device::InBlock>,
    mut prefix_steps: u64,
    mut prefix_retired: u64,
    mut target: &'g MachineTarget,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] retired: u64,
) -> (u64, Option<&'g MachineTarget>, u64) {
    use crate::jit_abi::machine::{MachineTlb, StringChainResult, STRING_RETIRED, STRING_STEPS};
    let view = ctx.ret_stack as *mut MachineTlb;
    // SAFETY: this vCPU alone runs this cold dispatcher.
    unsafe {
        (*compiled_string_state(view)).active = true;
    }
    let (code, ordinal, slot) = loop {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.entries += 1;
            counters.chained += 1;
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::ChainSlots);
        }
        *chained += 1;
        if target.edge & STRING_EDGE != 0 {
            // SAFETY: this vCPU's helper is not running while its budget is set.
            unsafe {
                (*view).budget = remaining - prefix_steps;
            }
        }
        ctx.machine_ordinal = 0;
        // SAFETY: the validated descriptor and executable entry are pinned by guard.
        let mut code = unsafe { crate::jit_abi::call_block_in_mode(target.entry, cpu, ctx) };
        #[cfg(debug_assertions)]
        if code == RET_MACHINE_DEFER {
            target.assert_sources(ctx);
        }
        if code == RET_CHAIN {
            let (next_code, last, prefix) = run_machine_chain(
                cpu,
                ctx,
                target.ir(),
                guard,
                lifetime,
                exit_word,
                remaining - prefix_steps,
                flags,
                edge,
                paging,
                chained,
                hook,
                #[cfg(any(test, feature = "test-hooks"))]
                counters,
                #[cfg(any(test, feature = "test-hooks"))]
                vm,
                #[cfg(any(test, feature = "test-hooks"))]
                (retired + prefix_retired),
            );
            code = next_code;
            target = last.unwrap_or(target);
            prefix_steps += prefix;
            prefix_retired += prefix;
        }
        let ordinal = ctx.machine_ordinal;
        if code == RET_LINK && ordinal & crate::jit_abi::machine::FAR_TRANSFER != 0 {
            // CS changed: complete through the far result's full context refresh.
            // Its next turn performs the ordinary guarded far-target lookup.
            #[cfg(any(test, feature = "test-hooks"))]
            far::note_far(counters, target.ir());
            break (
                RET_MACHINE_FAR_RESULT,
                (RET_LINK << 32) | (ordinal & (HELPER_DEFER | u64::from(u32::MAX))),
                0,
            );
        }
        let string = code == RET_MACHINE_STRING;
        let completed = if string { 1 } else { u64::from(target.icount) };
        let steps = if string {
            ordinal & STRING_STEPS
        } else {
            completed
        };
        if string && ordinal & STRING_RETIRED == 0 {
            break (code, ordinal, 0);
        }
        let next = if string {
            // SAFETY: this slot belongs to the unit just called under guard.
            let next = unsafe { (*(ctx.link_slot as *const AtomicU64)).load(Ordering::Acquire) };
            if next == 0 {
                break (code, ordinal, ctx.link_slot);
            }
            // SAFETY: filled slots name immutable descriptors retained by guard.
            unsafe { &*(next as *const MachineTarget) }
        } else if code == RET_STRING_EDGE {
            // SAFETY: the plain loop returned this still-pinned string edge.
            unsafe { &*(ctx.next_entry as *const MachineTarget) }
        } else {
            break (
                code,
                ordinal,
                if code == RET_LINK { ctx.link_slot } else { 0 },
            );
        };
        #[cfg(any(test, feature = "test-hooks"))]
        if string {
            edge_hook(vm, exit_word, retired + prefix_retired + completed);
        }
        if let Some(reason) = string_edge_end(
            cpu,
            next,
            lifetime,
            guard.epoch(),
            exit_word,
            remaining - prefix_steps - steps,
            flags,
            edge,
            paging,
            #[cfg(any(test, feature = "test-hooks"))]
            vm,
            #[cfg(any(test, feature = "test-hooks"))]
            counters,
        ) {
            #[cfg(any(test, feature = "test-hooks"))]
            census(counters, reason);
            #[cfg(not(any(test, feature = "test-hooks")))]
            let _ = reason;
            break (if string { code } else { RET_CHAIN }, ordinal, 0);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.continues += 1;
            counters.compiled_retired += completed;
            if string {
                counters.string_steps += steps;
                counters.string_entries += 1;
                counters.string_chains += 1;
            }
        }
        if let Some(hook) = hook {
            if string {
                hook.advance_string(next.ir(), steps);
            } else {
                hook.advance(next.ir(), completed);
            }
        }
        prefix_retired += completed;
        prefix_steps += steps;
        target = next;
    };
    // SAFETY: the caller consumes this payload after compiled execution ends.
    unsafe {
        (*compiled_string_state(view)).ctx = 0;
        (*compiled_string_state(view)).active = false;
        (*compiled_string_state(view)).result = Some(StringChainResult {
            code,
            ordinal,
            prefix_steps,
            prefix_retired,
            epoch: guard.epoch(),
            link_slot: slot,
        });
    }
    (RET_MACHINE_STRING_CHAIN, Some(target), 0)
}

/// The address of instruction `ordinal` of `ir` (its `InsnStart`).
pub(super) fn instruction_addr(ir: &IrBlock, ordinal: u64) -> u64 {
    match ir.ops[machine_jit::instruction_op(ir, ordinal)] {
        IrOp::InsnStart { guest_addr } => guest_addr,
        _ => unreachable!("an instruction marker"),
    }
}

/// Whether `rip` is where a block that completed may leave it: a static
/// target of its last transfer, its end after a fall-through, or anywhere
/// after an indirect one. A count charged for a block that stopped short
/// would leave RIP inside it (xj-to9.80).
pub(super) fn static_successor(ir: &IrBlock, rip: u64) -> bool {
    use crate::legacy::LegacyOp;
    let last = ir
        .ops
        .iter()
        .rev()
        .find(|op| !matches!(op, IrOp::Legacy(LegacyOp::SharedWalk)));
    match last {
        Some(IrOp::Branch {
            taken, fallthrough, ..
        })
        | Some(IrOp::LoopCx {
            taken, fallthrough, ..
        }) => rip == *taken || rip == *fallthrough,
        Some(IrOp::Legacy(LegacyOp::Loop { taken, next, .. })) => {
            rip == u64::from(*taken) || rip == u64::from(*next)
        }
        Some(IrOp::Jump {
            target: crate::ir::Val::Imm(target),
        }) => rip == *target,
        Some(IrOp::Jump { .. }) => true,
        Some(op) if machine_jit::far_op(op) => true,
        _ => rip == ir.guest_start + u64::from(ir.guest_len),
    }
}

impl Vcpu {
    /// `RET_MACHINE_DEFER` at `ordinal` of a chained Segmented block whose
    /// rest holds a proof the live caches no longer give (decision-34 §7,
    /// J5a note 8, `stale_proofs`): its `ordinal` completed instructions end
    /// the turn, with RIP at the deferred instruction, as a STOP does;
    /// nothing of that instruction committed (decision-30 §3).
    #[cold]
    #[inline(never)]
    pub(super) fn chained_defer(&mut self, ir: &IrBlock, ordinal: u64) -> Compiled {
        let c = ordinal & !HELPER_DEFER;
        debug_assert_eq!(
            self.cpu.rip,
            instruction_addr(ir, c),
            "a DEFER leaves RIP at its instruction"
        );
        let counters = self
            .legacy_execution
            .as_mut()
            .unwrap()
            .machine_jit
            .counters();
        if ordinal & HELPER_DEFER != 0 {
            counters.helper_defers += 1;
            #[cfg(any(test, feature = "test-hooks"))]
            {
                let cause = machine_jit::take_defer_cause(ir, c, &self.cpu);
                counters.defer_causes[usize::from(cause)] += 1;
            }
        } else {
            counters.unconditional_defers += 1;
        }
        counters.defers_at_zero += u64::from(c == 0);
        counters.compiled_retired += c;
        census(counters, CHAIN_END_DEFER);
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.chained_defers[1] += 1;
        }
        // Decision-34 §5 (J5b): a chained block may hold a load before the
        // deferred instruction (only its own exits end the chain); the turn
        // then ends with that load's context change, as a STOP does.
        if machine_jit::loads_before(ir, c) {
            return Compiled::Walk(machine_jit::completed_at_boundary(c, false, true));
        }
        Compiled::Done {
            count: c,
            stop: true,
        }
    }

    /// `RET_MACHINE_DEFER` at ordinal `c`: the interpreter walks the rest of
    /// the block in this turn, and the two counts merge (decision-29 §4).
    pub(super) fn deferred<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        c: u64,
        remaining: u64,
        exit_word: &AtomicU64,
    ) -> Progress {
        debug_assert!(c < u64::from(ir.icount), "a DEFER inside its block");
        debug_assert_eq!(
            self.cpu.rip,
            match ir.ops[machine_jit::instruction_op(ir, c)] {
                IrOp::InsnStart { guest_addr } => guest_addr,
                _ => unreachable!(),
            },
            "a DEFER leaves RIP at its instruction"
        );
        // Decision-34 (J5d): a real-mode Direct block's rest takes the walk
        // its block takes interpreted: the Shared one, or (J5b) for a block
        // holding a shared helper op the ordinary one below.
        let direct = ir
            .legacy_context
            .is_some_and(|c| c.segment_class == crate::SegmentClass::Direct);
        // Only a Direct block completes instructions before one that sets IF
        // (an STI); its other classes end blocks there.
        let remaining = if direct && !self.cpu.flags.if_ {
            self.deferred_alone(ir, c, remaining)
        } else {
            remaining
        };
        if direct && machine_jit::shared_walk(ir) {
            return self.deferred_direct::<ROUTED, ORDER>(vm, ir, c, remaining, exit_word);
        }
        // A device transfer the suffix serves in its pass is counted from c.
        if c != 0 {
            crate::vm::device::advance_armed(c);
        }
        let from = machine_jit::instruction_op(ir, c);
        // Decision-34 (J5e, J5c): a Checked block's rest takes its
        // ordinary walk (`execute_instructions_from`, the V86 pass in V86),
        // including paged V86. Unpaged Checked blocks may serve a port in
        // process inside the block (`BlockPass::port`); paged V86 port
        // instructions stay interpreted singletons.
        // A Direct block's (J5b) takes the ordinary walk as well; its IN and
        // OUT always defer.
        let checked = ir
            .legacy_context
            .is_some_and(|c| c.segment_class == crate::SegmentClass::Checked);
        if checked {
            self.want_port(vm, &ir.ops[from..]);
        }
        // xj-to9.79: a singleton outside the ordinary walk takes the walk the
        // dispatcher gives it (`BlockWalk::Protected`), which raises the
        // #GP, consults the I/O bitmap and issues the port exit itself.
        if !direct
            && ir.icount == 1
            && (machine_jit::system_singleton(ir) || !checked && !machine_jit::ordinary_walk(ir))
        {
            let suffix = if context.paging_enabled {
                // A compiled string resumes after filling its missing view
                // entry; only the deferred element belongs to this suffix.
                self.execute_paged::<ROUTED, ORDER, false>(vm, ir, context, 1, false)
            } else {
                let model = self.legacy_model.unwrap();
                let retired = self.retired;
                self.legacy_execution
                    .as_mut()
                    .unwrap()
                    .execute_protected_block::<ROUTED, ORDER, false>(
                        ir,
                        &mut self.cpu,
                        &vm.mem,
                        &mut self.interp_scratch,
                        model,
                        retired,
                    )
            };
            let counters = self
                .legacy_execution
                .as_mut()
                .unwrap()
                .machine_jit
                .counters();
            counters.defers_at_zero += 1;
            counters.suffix[machine_jit::suffix_kind(&suffix)] += 1;
            return suffix;
        }
        // Decision-32 §3: a paged block's rest takes the paged walk, which
        // walks, sets A and D, raises #PF and publishes CR2 itself.
        let suffix = if self.cpu.legacy.cr0 & (1 << 31) != 0 {
            self.execute_paged_from::<ROUTED, ORDER, false>(vm, ir, remaining - c, from)
        } else {
            let execution = self.legacy_execution.as_mut().unwrap();
            machine_jit::execute_suffix::<ROUTED, ORDER>(
                ir,
                &mut self.cpu,
                &vm.mem,
                &mut self.interp_scratch,
                remaining - c,
                exit_word,
                &mut execution.task_switch,
                from,
            )
        };
        // Ordinary blocks hold no string instruction but a Direct block's
        // (J5b), whose REP iterations are steps that retire nothing: every
        // other step the suffix took retired one, and RIP stands where the
        // merged count says.
        debug_assert!(
            direct || suffix.steps == suffix.retired,
            "a suffix step that retired nothing"
        );
        debug_assert!(
            c + suffix.retired >= u64::from(ir.icount)
                || self.cpu.rip == instruction_addr(ir, c + suffix.retired),
            "a suffix stopped at {:#x} after {} instructions",
            self.cpu.rip,
            c + suffix.retired
        );
        let execution = self.legacy_execution.as_mut().unwrap();
        let counters = execution.machine_jit.counters();
        counters.compiled_retired += c;
        counters.defers_at_zero += u64::from(c == 0);
        counters.suffix[machine_jit::suffix_kind(&suffix)] += 1;
        Progress {
            steps: c + suffix.steps,
            retired: c + suffix.retired,
            ..suffix
        }
    }

    /// The budget of a deferred rest with IF = 0: its deferred instruction
    /// alone while an interrupt input waits for IF (a pending IRQ, INTR or a
    /// stop-when-ready run) and the block can set IF before its last
    /// instruction. The dispatcher runs such a block one unit at a time
    /// (`stop_when_ready_capped`, `device::Run::cap`), so a turn's first
    /// block that can is never compiled in it; but a chain enters one without
    /// the dispatcher, and compiled code never sets IF inside a block, so the
    /// chained block reaches the instruction that does by a DEFER. The
    /// interrupt is recognized at the boundary after that instruction, or the
    /// one after the STI shadow's (SDM Vol 2B STI p. 4-672; Vol 3A §7.8.1
    /// p. 7-8), which the next turns find (xj-to9.145).
    #[cold]
    #[inline(never)]
    fn deferred_alone(&self, ir: &IrBlock, c: u64, remaining: u64) -> u64 {
        let stop_when_ready = self
            .legacy_execution
            .as_ref()
            .and_then(|execution| execution.machine_jit.compiling.as_deref())
            .is_some_and(|state| state.stop_when_ready);
        if (self.pending_irq.is_some() || self.device_cpu().intr || stop_when_ready)
            && crate::vm::device::sets_if_before_last(ir)
        {
            remaining.min(c + 1)
        } else {
            remaining
        }
    }

    /// `RET_MACHINE_DEFER` at ordinal `c` of a real-mode Direct block
    /// (decision-34, J5d): the Shared walk of its instructions from `c`, in
    /// this turn, as `execute_block` walks the whole block. The walk starts
    /// at a block's first op, so from `c` > 0 it walks the block's suffix
    /// (`direct_suffix`), a block of the same instructions whose armed
    /// in-block hook counts from `c`. Nothing the compiled prefix completed
    /// arms a shadow or takes an event. A defer before instruction zero
    /// retains an entry's inhibition, including on a fault before retirement.
    #[cold]
    #[inline(never)]
    fn deferred_direct<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        c: u64,
        remaining: u64,
        exit_word: &AtomicU64,
    ) -> Progress {
        let suffix = if c == 0 {
            ir.clone()
        } else {
            let suffix = self
                .legacy_execution
                .as_mut()
                .unwrap()
                .machine_jit
                .compiling
                .as_deref_mut()
                .expect("a compiling run")
                .direct_suffix(ir, c);
            crate::vm::device::rebase_armed(&suffix, c);
            suffix
        };
        self.want_port(vm, &suffix.ops);
        let progress = crate::interp::legacy::execute_shared::<ROUTED, ORDER, false, true, false>(
            &suffix,
            &mut self.cpu,
            &vm.mem,
            &mut self.interp_scratch,
            remaining - c,
            exit_word,
            c == 0 && self.sti_shadow,
            if c == 0 { self.ss_shadow } else { 0 },
            false,
            self.nmi_state & NMI_BLOCKED != 0,
        );
        if c != 0 {
            crate::vm::device::rebase_armed(ir, 0);
        }
        let counters = self
            .legacy_execution
            .as_mut()
            .unwrap()
            .machine_jit
            .counters();
        counters.compiled_retired += c;
        counters.defers_at_zero += u64::from(c == 0);
        counters.suffix[machine_jit::suffix_kind(&progress)] += 1;
        Progress {
            steps: c + progress.steps,
            retired: c + progress.retired,
            ..progress
        }
    }

    /// A deferred Direct or Checked instruction, `ops` from its marker, that
    /// is an IN or OUT of a port served in process, in a run without the
    /// in-block hook: runs create it from now on (`Compiling::ports_wanted`),
    /// as `singleton_admitted` asks.
    fn want_port(&mut self, vm: &Vm, ops: &[IrOp]) {
        let port = ops
            .iter()
            .skip(1)
            .take_while(|op| !matches!(op, IrOp::InsnStart { .. }));
        let Some((port, size)) = port
            .filter_map(|op| match op {
                IrOp::PortIo { port, size, .. } => Some((*port, *size)),
                _ => None,
            })
            .next()
        else {
            return;
        };
        let port = match port {
            crate::ir::Val::Imm(port) => port & 0xffff,
            crate::ir::Val::Temp(_) => self.cpu.gpr[2] & 0xffff,
        };
        if vm
            .device_table
            .serves(crate::vm::device::DeviceSpace::Port, port, size)
        {
            if let Some(state) = self
                .legacy_execution
                .as_mut()
                .unwrap()
                .machine_jit
                .compiling
                .as_deref_mut()
            {
                state.ports_wanted = true;
            }
        }
    }
}
