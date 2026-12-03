//! Cold continuation and full-key validation for compiled far transfers.
use super::*;

// Internal continuation states; generated units use tagged RET_LINK.
const RET_MACHINE_FAR: u64 = 0x100;
const RET_MACHINE_FAR_LINK: u64 = 0x101;

/// Whether `code` is one of the two far continuation states. An exact test:
/// the chain's internal codes (`UNEQUAL_EDGE`, `INVALID_SEGMENT_RETURN`) have
/// every low bit set, and an unequal edge after a far target is no far end.
#[inline(always)]
pub(super) const fn is_far(code: u64) -> bool {
    code == RET_MACHINE_FAR || code == RET_MACHINE_FAR_LINK
}

fn continuation_code(code: u64, ctx: &MemCtx) -> u64 {
    if code == RET_LINK && ctx.machine_ordinal & crate::jit_abi::machine::FAR_TRANSFER != 0 {
        if ctx.next_entry == 0 {
            RET_MACHINE_FAR_LINK
        } else {
            RET_MACHINE_FAR
        }
    } else {
        code
    }
}

// A refused ordinary walk can still be a far singleton. A tail call keeps
// the ordinary admission's cached path free of a frame for this scan.
#[cold]
#[inline(never)]
pub(super) fn admitted(cpu: &CpuState, ir: &Arc<IrBlock>) -> bool {
    checked_page(cpu, ir) && machine_jit::far_block(ir)
}

#[cold]
#[inline(never)]
pub(super) fn far_progress(result: Compiled) -> Compiled {
    let mut progress = match result {
        Compiled::Done { count, .. } => machine_jit::completed_at_boundary(count, false, true),
        Compiled::Walk(progress) => progress,
    };
    match &mut progress.outcome {
        Some(Ok(outcome)) => outcome.context_changed = true,
        None => {
            progress.outcome =
                machine_jit::completed_at_boundary(progress.retired, false, true).outcome
        }
        Some(Err(_)) => {}
    }
    Compiled::Walk(progress)
}

#[cfg(any(test, feature = "test-hooks"))]
pub(super) fn note_far(counters: &mut MachineJitCounters, ir: &IrBlock) {
    match ir.ops.last() {
        Some(crate::ir::IrOp::Legacy(crate::legacy::LegacyOp::Transfer { .. })) => {
            counters.compiled_far_calls += 1
        }
        Some(crate::ir::IrOp::Legacy(crate::legacy::LegacyOp::Return { far: true, .. })) => {
            counters.compiled_far_returns += 1
        }
        _ => unreachable!("a completed compiled far transfer"),
    }
}

#[cold]
fn far_chain_target(
    cpu: &CpuState,
    model: crate::LegacyCpuModel,
    paging: Option<&crate::vm::legacy::paging::State>,
    target: &MachineTarget,
) -> bool {
    let cs = cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize];
    let Ok(context) = crate::derive_legacy_context(model, cpu) else {
        return false;
    };
    if target.ir().guest_start != cpu.rip
        || target.flags != CodeShape::live(context, cpu, Some(model)).unit_flags()
        || target.code_segment != (cs.base, cs.limit, cs.attributes)
        || target.mxcsr_mode != cpu.mxcsr & crate::jit_abi::fp::MODE_MASK
        || target.edge & STRING_EDGE != 0
    {
        return false;
    }
    if !context.paging_enabled {
        return true;
    }
    let Some(paging) = paging else { return false };
    let linear = code_linear(cpu, cpu.rip) as u32;
    let mut tlb = paging.tlb.borrow_mut();
    if crate::interp::legacy::paging::fetched_bus(cpu, &tlb, linear).is_none() {
        return false;
    }
    let Some(physical) = tlb.fetch_hit(cpu, linear) else {
        return false;
    };
    let bus = crate::legacy::physical_span(cpu, u32::MAX, u64::from(physical), 1).0;
    target.edge == edge_key(target.flags, u64::from(linear), bus)
}

// Borrowed only for the cold link completion. The returned target stays pinned
// until the caller clones its IR and drops its guard on the ordinary path.
pub(super) struct Turn<'a, 'g, 'c> {
    pub(super) cpu: &'a mut CpuState,
    pub(super) ctx: &'a mut MemCtx,
    pub(super) ir: &'a IrBlock,
    pub(super) guard: &'g crate::code_lifetime::ExecutionGuard<'c>,
    pub(super) lifetime: &'a crate::code_lifetime::CodeLifetime,
    pub(super) exit_word: &'a AtomicU64,
    pub(super) remaining: u64,
    pub(super) model: Option<crate::LegacyCpuModel>,
    pub(super) cur: Option<&'g MachineTarget>,
    pub(super) prefix: u64,
    pub(super) context: MachineContext,
    pub(super) paging: Option<&'a crate::vm::legacy::paging::State>,
    pub(super) chained: &'a mut u64,
    pub(super) hook: Option<&'a crate::vm::device::InBlock>,
    pub(super) boundary: &'a MachineBoundary,
    pub(super) vm: &'a Vm,
    pub(super) epoch: u64,
    pub(super) retired: u64,
    pub(super) next_fill: &'a mut Option<Fill>,
    #[cfg(any(test, feature = "test-hooks"))]
    pub(super) counters: &'a mut MachineJitCounters,
}

#[cold]
#[inline(never)]
pub(super) fn finish<'g>(turn: Turn<'_, 'g, '_>) -> (u64, Option<&'g MachineTarget>, u64) {
    // The helper preserves the CPU inputs of the source flags. Reconstruct
    // them here so ordinary turns need no optional flag tag.
    let far_flags = CodeShape::live(turn.context, turn.cpu, turn.model).unit_flags();
    let model = turn.model.unwrap();
    let (code, cur, prefix) = run_far_chain(
        turn.cpu,
        turn.ctx,
        turn.ir,
        turn.guard,
        turn.lifetime,
        turn.exit_word,
        turn.remaining,
        RET_LINK,
        model,
        turn.cur,
        turn.prefix,
        far_flags,
        0,
        turn.paging,
        turn.chained,
        turn.hook,
        turn.boundary,
        turn.vm,
        #[cfg(any(test, feature = "test-hooks"))]
        turn.counters,
        #[cfg(any(test, feature = "test-hooks"))]
        turn.retired,
    );
    let code = if is_far(code) { RET_LINK } else { code };
    let n_last = cur.map_or(u64::from(turn.ir.icount), |t| u64::from(t.icount));
    if code == RET_LINK {
        *turn.next_fill = Some(Fill {
            slot: turn.ctx.link_slot,
            target: turn.cpu.rip,
            flags: crate::derive_legacy_context(model, turn.cpu).map_or(0, |c| {
                CodeShape::live(c, turn.cpu, Some(model)).unit_flags()
            }),
            epoch: turn.epoch,
            retired: turn.retired + prefix + n_last,
            code_segment: turn.cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize],
        });
    }
    assert!(
        code <= RET_MACHINE_STRING,
        "invalid compiled far continuation"
    );
    let ordinal = turn.ctx.machine_ordinal & (HELPER_DEFER | u64::from(u32::MAX));
    turn.ctx.machine_ordinal = ordinal | (code << 32);
    (RET_MACHINE_FAR_RESULT, cur, prefix)
}

// Continue after a completed CS change; ordinary edges keep their loop.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_far_chain<'g>(
    cpu: &mut CpuState,
    ctx: &mut MemCtx,
    ir: &IrBlock,
    guard: &'g crate::code_lifetime::ExecutionGuard<'_>,
    lifetime: &crate::code_lifetime::CodeLifetime,
    exit_word: &AtomicU64,
    remaining: u64,
    mut code: u64,
    model: crate::LegacyCpuModel,
    mut start: Option<&'g MachineTarget>,
    mut prefix: u64,
    mut chain_flags: u32,
    mut chain_edge: u64,
    paging: Option<&crate::vm::legacy::paging::State>,
    chained: &mut u64,
    hook: Option<&crate::vm::device::InBlock>,
    boundary: &MachineBoundary,
    vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
    #[cfg(any(test, feature = "test-hooks"))] retired: u64,
) -> (u64, Option<&'g MachineTarget>, u64) {
    #[cfg(debug_assertions)]
    // SAFETY: ret_stack names the run's retained MachineTlb for this chain.
    let _tlb_guard = unsafe { &*(ctx.ret_stack as *const crate::jit_abi::machine::MachineTlb) }
        .assert_tlb_unchanged();
    code = continuation_code(code, ctx);
    let follow = !boundary.compiled_epilogue && chains(vm);
    #[cfg(feature = "test-hooks")]
    let follow = follow && !paging.is_some_and(|p| p.test_complete);
    if !follow {
        #[cfg(any(test, feature = "test-hooks"))]
        note_far(counters, start.map_or(ir, |t| t.ir()));
        return (code, start, prefix);
    }
    loop {
        let first = start.map_or(ir, |t| &**t.ir());
        let (returned, last, local) = if is_far(code) {
            (code, None, 0)
        } else {
            run_machine_chain_segment(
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
            )
        };
        code = continuation_code(returned, ctx);
        assert!(
            code != INVALID_SEGMENT_RETURN,
            "invalid compiled Machine return code"
        );
        prefix += local;
        let cur = last.or(start);
        if is_far(code) {
            #[cfg(any(test, feature = "test-hooks"))]
            note_far(counters, cur.map_or(ir, |t| t.ir()));
        }
        if code != UNEQUAL_EDGE && code != RET_MACHINE_FAR {
            return (code, cur, prefix);
        }
        let far = code == RET_MACHINE_FAR;
        code = RET_CHAIN;
        // SAFETY: the segment loaded this descriptor under the same guard;
        // `ctx` is per-vCPU and unchanged since that segment returned.
        let t = unsafe { &*(ctx.next_entry as *const MachineTarget) };
        let completed = cur.map_or(u64::from(ir.icount), |t| u64::from(t.icount));
        let done = prefix + completed;
        let fits = remaining - done >= u64::from(t.icount);
        let matched = if far {
            #[cfg(any(test, feature = "test-hooks"))]
            edge_hook(vm, exit_word, retired + done);
            let valid = exit_word.load(Ordering::Relaxed) == 0
                && lifetime.epoch() == guard.epoch()
                && far_chain_target(cpu, model, paging, t);
            #[cfg(any(test, feature = "test-hooks"))]
            if valid && fits {
                counters.far_chains += 1;
            }
            if valid {
                chain_flags = t.flags;
                chain_edge = t.edge;
            }
            valid
        } else {
            paged_chain_target(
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
            )
        };
        if !matched || !fits {
            let reason = if matched {
                CHAIN_END_BUDGET
            } else if t.edge & STRING_EDGE != 0 {
                CHAIN_END_STRING
            } else if t.flags != chain_flags {
                CHAIN_END_FLAGS
            } else {
                CHAIN_END_PAGE
            };
            #[cfg(any(test, feature = "test-hooks"))]
            census(counters, reason);
            #[cfg(not(any(test, feature = "test-hooks")))]
            let _ = reason;
            if far {
                code = RET_LINK;
            }
            return (code, cur, prefix);
        }
        debug_assert_eq!(cpu.rip, t.ir().guest_start, "a chained block's entry");
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.continues += 1;
            counters.compiled_retired += completed;
            counters.entries += 1;
            counters.chained += 1;
            counters.chained_loads +=
                machine_jit::continuing_loads(cur.map_or(ir, |t| &**t.ir()), completed);
        }
        if let Some(hook) = hook {
            if far {
                hook.reload_code_segment(cpu.cs);
            }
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
        code = continuation_code(
            unsafe { crate::jit_abi::call_block_in_mode(t.entry, cpu, ctx) },
            ctx,
        );
        #[cfg(debug_assertions)]
        if code == RET_MACHINE_DEFER {
            t.assert_sources(ctx);
        }
        if code != RET_CHAIN && !is_far(code) {
            return (code, start, prefix);
        }
    }
}

impl Vcpu {
    /// Finish a turn whose compiled prefix changed CS. Kept off ordinary
    /// completions so their result and chain state remain unchanged.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn far_result<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        code: u64,
        ordinal: u64,
        remaining: u64,
        exit_word: &AtomicU64,
    ) -> Compiled {
        let ordinal = if code == RET_MACHINE_BOUNDARY {
            ordinal & !crate::jit_abi::machine::BOUNDARY_SEGMENT_LOAD
        } else {
            ordinal
        };
        let result =
            if code == RET_MACHINE_DEFER && stale_proofs(&self.cpu, ir, ordinal & !HELPER_DEFER) {
                self.chained_defer(ir, ordinal)
            } else {
                #[cfg(any(test, feature = "test-hooks"))]
                if code == RET_MACHINE_DEFER {
                    self.legacy_execution
                        .as_mut()
                        .unwrap()
                        .machine_jit
                        .counters()
                        .chained_defers[0] += 1;
                }
                self.machine_result::<ROUTED, ORDER>(
                    vm,
                    ir,
                    ir.legacy_context.unwrap_or(context),
                    code,
                    ordinal,
                    remaining,
                    exit_word,
                )
            };
        far_progress(result)
    }
}
