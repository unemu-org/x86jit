//! Admission of a compiled Machine turn: the VM-level gates, the class, walk
//! and page checks of a block, and the test-only refusal census tallies.
use super::*;

/// xj-to9.79: whether a singleton block outside the ordinary walk is one
/// compiled code completes now (`machine_jit::system_singleton`,
/// `system_entry`). An IN or OUT of a port the device table serves needs the
/// run's in-block hook; without one it stays interpreted, and the vCPU asks
/// for the hook from its next run on (`Compiling::ports_wanted`), so a run
/// whose code never reaches such a port arms none. xj-to9.76: a MOVS, STOS
/// or LODS singleton (`machine_jit::string_singleton`) is admitted too. Out
/// of line: the turn of an ordinary block never reaches it.
#[cold]
#[inline(never)]
pub(super) fn singleton_admitted(
    cpu: &CpuState,
    vm: &Vm,
    ir: &IrBlock,
    hook: Option<&crate::vm::device::InBlock>,
    compiling: Option<&mut Compiling>,
) -> bool {
    if !machine_jit::system_singleton(ir) {
        return machine_jit::string_singleton(ir);
    }
    machine_jit::system_entry(ir, cpu, |port, size| {
        let served =
            vm.device_table
                .serves(crate::vm::device::DeviceSpace::Port, u64::from(port), size);
        if served && hook.is_none() {
            if let Some(state) = compiling {
                state.ports_wanted = true;
            }
        }
        served && hook.is_some()
    })
}

/// Test-only: which E2 walk refusal a block outside the ordinary walk is.
#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
pub(super) fn walk_refusal(ir: &IrBlock) -> usize {
    use crate::ir::IrOp;
    use crate::legacy::LegacyOp as L;
    let has = |f: fn(&IrOp) -> bool| ir.ops.iter().any(f);
    if has(|op| matches!(op, IrOp::Legacy(L::String { .. }))) {
        REFUSE_WALK_STRING
    } else if has(|op| {
        matches!(
            op,
            IrOp::PortIo { .. }
                | IrOp::PortString { .. }
                | IrOp::Legacy(L::Privileged {
                    kind: crate::legacy::PrivilegeCheck::IoPort { .. }
                        | crate::legacy::PrivilegeCheck::RepIoPort { .. }
                })
        )
    }) {
        REFUSE_WALK_PORT
    } else {
        REFUSE_WALK
    }
}

/// Test-only tally of a refusal (`MachineJitCounters::refusals`), and the
/// row the turn's walk retires into (`Compiling::row`).
#[cfg(any(test, feature = "test-hooks"))]
#[inline(always)]
pub(super) fn tally_refusal(state: &mut Compiling, index: usize) {
    state.counters.refusals[index] += 1;
    state.row = Some(index as u8);
}

/// Test-only tally of a refusal's class (`ClassCensus`), when the census is
/// on, for the walk's retired count to follow.
#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
pub(super) fn tally_class(
    state: &mut Compiling,
    index: usize,
    class: impl FnOnce() -> &'static str,
) {
    if let Some(classes) = state.classes.as_deref_mut() {
        let key = (MachineJitCounters::REFUSAL_NAMES[index], class());
        classes.classes.entry(key).or_default().0 += 1;
        classes.pending = Some(key);
    }
}

/// Test-only: the boundary terms that forced one step (`MachineBoundary`'s
/// `one_step_why`), named for the class census.
#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
pub(super) fn one_step_class(why: u8) -> &'static str {
    let names = [
        "single-step run",
        "a20 pending",
        "stop when irq ready",
        "external one-step",
    ];
    let named: Vec<&str> = names
        .iter()
        .enumerate()
        .filter(|(bit, _)| why & (1 << bit) != 0)
        .map(|(_, name)| *name)
        .collect();
    if named.is_empty() {
        "unnamed"
    } else {
        intern(named.join(" + "))
    }
}

/// Test-only: `name`, interned for the class census.
#[cfg(any(test, feature = "test-hooks"))]
pub(super) fn intern(name: String) -> &'static str {
    static NAMES: std::sync::Mutex<Option<std::collections::HashSet<&'static str>>> =
        std::sync::Mutex::new(None);
    let mut names = NAMES.lock().unwrap();
    let names = names.get_or_insert_with(Default::default);
    if let Some(known) = names.get(name.as_str()) {
        return known;
    }
    let leaked: &'static str = Box::leak(name.into_boxed_str());
    names.insert(leaked);
    leaked
}

/// Test-only: a short name of the instruction class of an E2 walk refusal's
/// block: the first op outside the ordinary Flat32 walk (`flat32_ordinary`),
/// with port accesses, CLI/STI and PUSHF/POPF named by instruction.
#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
pub(super) fn walk_class(ir: &IrBlock, paged: bool) -> &'static str {
    use crate::ir::{IrOp, Val};
    use crate::legacy::LegacyOp as L;
    let variant = |debug: String| {
        debug
            .split(|c: char| !c.is_alphanumeric())
            .next()
            .unwrap_or("op")
            .to_owned()
    };
    let name = ir
        .ops
        .iter()
        .find_map(|op| match op {
            IrOp::PortIo {
                port,
                size,
                dir_out,
                ..
            } => Some(format!(
                "{} {} size {size}",
                if *dir_out { "OUT" } else { "IN" },
                if matches!(port, Val::Imm(_)) {
                    "imm8"
                } else {
                    "DX"
                }
            )),
            _ => None,
        })
        .or_else(|| {
            ir.ops.iter().find_map(|op| match op {
                IrOp::SetIf { value: false } => Some("CLI".to_owned()),
                IrOp::SetIf { value: true } => Some("STI".to_owned()),
                IrOp::Hlt => Some("HLT".to_owned()),
                IrOp::Legacy(L::Flags { pop: false, size }) => Some(format!("PUSHF size {size}")),
                IrOp::Legacy(L::Flags { pop: true, size }) => Some(format!("POPF size {size}")),
                IrOp::Legacy(L::Privileged { .. }) | IrOp::InsnStart { .. } => None,
                IrOp::Legacy(inner) if machine_jit::outside_ordinary_walk(op) => {
                    Some(variant(format!("{inner:?}")))
                }
                op if machine_jit::outside_ordinary_walk(op) => Some(variant(format!("{op:?}"))),
                _ => None,
            })
        })
        .or_else(|| {
            ir.ops.iter().find_map(|op| match op {
                IrOp::Legacy(L::Privileged { kind }) => Some(format!("privileged {kind:?}")),
                _ => None,
            })
        })
        .unwrap_or_else(|| "ordinary".to_owned());
    intern(if paged { format!("paged {name}") } else { name })
}

/// Whether a VM compiles its Machine blocks in production (decision-30 §2,
/// items 1-3, item 1 as decision-37 amends it): hotness-gated tier-up and
/// [`admits`]. With background tier-up the worker compiles a hot block;
/// without, the vCPU compiles it at T1 (`tier_up`).
pub(super) fn production(vm: &Vm) -> bool {
    vm.tier_up_after.is_some() && admits(vm)
}

/// Whether this run of a Machine VM compiles: in production, or under a test
/// mode. Scripted units run no generated code, so they need no admission.
pub(super) fn compiles(vm: &Vm) -> bool {
    production(vm)
        || match vm.machine_jit {
            MachineJitMode::Off => false,
            MachineJitMode::Scripted(_) => true,
            _ => admits(vm),
        }
}

/// Whether a VM may run compiled Machine code at all, in production or in
/// a test mode: a backend that compiles Machine IR and has code space left,
/// and memory that does not recover host faults (decision-30 Q7). Sparse
/// backing compiles too (decision-33; the Application profile keeps it on
/// the checked interpreter, spec §4.1).
///
/// Decision-33 invariant: every host byte a compiled Machine unit reads or
/// writes inline lies in a mapped region, hence on a committed host page
/// (`Memory::map` commits before it publishes the region). The view fills
/// only frames inside one RAM or ROM region (`Memory::fast_frame`); live
/// fields lie in their unit's fetched bytes, and `Vm::unmap` drops the
/// units of the frames it unmaps; regions change only under `&mut Vm`, and
/// `State::begin_run` empties the view when the mapping changed. A new
/// inline access class must keep it.
pub(super) fn admits(vm: &Vm) -> bool {
    !vm.mem.host_fault_recovery()
        && vm.backend.compiles_machine()
        && !vm.backend.code_space_exhausted()
}

/// The linear address of the instruction at `eip` in the code segment:
/// the CS base plus the offset, mod 2^32 (SDM Vol 3A §3.4.3). Flat32's base
/// is zero; a real-mode Direct block's is CS << 4 (80386 PRM §14.1 p. 14-1),
/// and its blocks name IPs (`IrBlock::guest_start`). A Checked block's is
/// its cache's (J5e): kept from protected mode or a reset fetch in big
/// real mode, CS << 4 in V86.
#[inline(always)]
pub(super) fn code_linear(cpu: &CpuState, eip: u64) -> u64 {
    let base = cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize].base;
    (u64::from(base) + eip) & 0xffff_ffff
}

/// The bus address of a block (decision-30 §2, decision-32 §4, decision-34
/// §4): its linear start (`code_linear`) through the model's bus mask and
/// A20 with paging off; with paging on, through the TLB entry its fetch
/// used, which a held paged proof keeps (`paging::State::holds`, the TLB
/// token). `None` if the TLB holds none.
pub(super) fn block_bus(
    cpu: &CpuState,
    paging: Option<&super::paging::State>,
    context: MachineContext,
    ir: &IrBlock,
) -> Option<u64> {
    linear_bus(
        cpu,
        paging,
        context,
        code_linear(cpu, ir.guest_start & 0xffff_ffff),
    )
}

/// [`block_bus`] of a linear start.
#[inline(always)]
pub(super) fn linear_bus(
    cpu: &CpuState,
    paging: Option<&super::paging::State>,
    context: MachineContext,
    linear: u64,
) -> Option<u64> {
    if !context.paging_enabled {
        return Some(
            crate::legacy::physical_span(
                cpu,
                crate::legacy::physical_mask(context.generation),
                linear,
                1,
            )
            .0,
        );
    }
    crate::interp::legacy::paging::fetched_bus(cpu, &paging?.tlb.borrow(), linear as u32)
}

/// Decision-34 §4 (J5e): a Checked block's bytes lie in one 4 KiB linear
/// page, so its bus span (`unit_sources`) is one span under A20 and the
/// bus mask, which never split a page. The lift ends a block at its
/// linear page's end, but keeps a first instruction that straddles one.
/// J5a: an unpaged Segmented block's too, and every paged block's, whose
/// one page is then one frame (`paged_entry`); Flat32's linear address is
/// its EIP.
#[inline(always)]
pub(super) fn checked_page(cpu: &CpuState, ir: &IrBlock) -> bool {
    (code_linear(cpu, ir.guest_start & 0xffff_ffff) & 0xfff) + u64::from(ir.guest_len) <= 0x1000
}

/// Decision-34 §2: Checked ordinary blocks and paged V86 flag
/// singletons. The memo records the IR's lowering classification; the walk
/// and single-page checks still belong to this entry.
#[inline(never)]
pub(super) fn checked_admitted(
    cpu: &CpuState,
    ir: &Arc<IrBlock>,
    walk: BlockWalk,
    paged: bool,
    singleton: bool,
    state: &State,
) -> bool {
    let walked = if paged {
        matches!(walk, BlockWalk::Paged) || singleton
    } else {
        matches!(walk, BlockWalk::Direct)
    };
    walked
        && checked_page(cpu, ir)
        && (!paged || cpu.rflags_system & 0x3000 == 0x3000 || !machine_jit::system_singleton(ir))
        && (state.admitted_ir(ir, Admission::Checked) || machine_jit::checked_block(ir))
}

/// Decision-34 §2 (J5a): whether a Segmented block is admitted: on its
/// ordinary walk, unpaged the ordinary one with its bytes in one linear page
/// (`checked_page`), paged the paged one (whose page `paged_entry` tests),
/// and a block `machine_jit::segmented_block` lowers. A flag singleton may
/// also take the Protected walk. Out of line, so the Flat32 turn keeps its code.
#[inline(never)]
pub(super) fn segmented_admitted(
    cpu: &CpuState,
    ir: &Arc<IrBlock>,
    walk: BlockWalk,
    paged: bool,
    singleton: bool,
    state: &State,
) -> bool {
    let walked = if paged {
        matches!(walk, BlockWalk::Paged) || singleton
    } else {
        (matches!(walk, BlockWalk::Direct) || singleton) && checked_page(cpu, ir)
    };
    if !walked {
        return ir.link_exit && far::admitted(cpu, ir);
    }
    state.admitted_ir(ir, Admission::Segmented) || machine_jit::segmented_block(ir)
}

/// Decision-34 §2 (J5d): whether a real-mode Direct block is admitted: a
/// block `machine_jit::direct_block` lowers, on the Shared walk (its lift
/// ends in the walk marker) or (J5b) on the ordinary Direct walk, which a
/// block holding a shared helper op (a segment load, a far transfer,
/// PUSHF/POPF, ENTER/LEAVE) takes. On the ordinary walk only a block the
/// Direct resolver lifted: the masked-bus lift (A20 off with a selector
/// above F000h, not `raw_direct`) takes the same walk one instruction at a
/// time, and stays interpreted. Out of line, so the Flat32 turn keeps its
/// code.
#[inline(never)]
pub(super) fn direct_admitted(
    cpu: &CpuState,
    ir: &Arc<IrBlock>,
    walk: BlockWalk,
    state: &State,
) -> bool {
    let shared = machine_jit::shared_walk(ir);
    let walked = match walk {
        BlockWalk::Shared => shared,
        BlockWalk::Direct => !shared && super::raw_direct(cpu),
        _ => false,
    };
    walked && (state.admitted_ir(ir, Admission::Direct) || machine_jit::direct_block(ir))
}

/// Decision-32 §2: a paged block may enter a compiled unit when its bytes
/// lie in one 4 KiB linear page (so one frame), no paged transaction or port
/// completion is outstanding (E9), and the block came from a paged proof
/// this turn, by a hit or a link the paged path validated (E10): its TLB
/// token is the entry check that the fetch translation is the lifted one.
/// The page is the block's linear one (decision-34 §4, J5a): a Segmented
/// block's EIP is an offset in a code segment whose base need not be page
/// aligned (`checked_page`).
#[inline(always)]
pub(super) fn paged_entry(
    cpu: &CpuState,
    paging: Option<&super::paging::State>,
    ir: &Arc<IrBlock>,
) -> bool {
    checked_page(cpu, ir) && paging.is_some_and(|state| state.idle() && state.holds(ir))
}

impl Vcpu {
    // Keep the quiet budget and its compiled call together: otherwise LLVM
    // carries a second budget through ordinary interpreted turns.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::vm::legacy) fn held_progress<
        const ROUTED: bool,
        const ORDER: u8,
        const DEVICES: bool,
    >(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        walk: BlockWalk,
        context: MachineContext,
        remaining: u64,
        boundary: &mut MachineBoundary,
        ctx: &mut MemCtx,
        exit_word: &AtomicU64,
        hook: Option<&crate::vm::device::InBlock>,
        options: StepOptions,
        devices: &mut crate::vm::device::Run<'_>,
        steps: u64,
        limit: Option<u64>,
    ) -> Option<(Compiled, Option<Chain>)> {
        let remaining = if self.held_block(options, boundary, exit_word) {
            let remaining = limit.map_or(u64::MAX, |limit| limit - steps);
            if DEVICES {
                devices.cap(self, ir, steps, remaining)
            } else {
                remaining
            }
        } else {
            remaining
        };
        if let Some(hook) = hook {
            hook.arm_compiled(devices, self, ir, steps);
        }
        self.machine_progress::<ROUTED, ORDER>(
            vm, ir, walk, context, remaining, boundary, ctx, exit_word, hook,
        )
    }

    /// With no event due after the held instruction, the existing whole-unit
    /// boundary is sufficient. Eventful entries retain their one-step cap.
    #[inline(always)]
    fn held_block(
        &self,
        options: StepOptions,
        boundary: &MachineBoundary,
        exit_word: &AtomicU64,
    ) -> bool {
        (self.sti_shadow || self.ss_shadow & SS_HOLD != 0)
            && !boundary.single_step
            && !boundary.irq_pending
            && !boundary.task_pending
            && !boundary.pending_io
            && !boundary.instruction_retry
            && !options.stop_when_irq_ready
            && !self.device_cpu().intr
            && !self.device_cpu().invalidate
            && exit_word.load(Ordering::Relaxed) & (EXIT_REQUESTED | NMI_EDGE) == 0
            && self.legacy_execution.as_ref().is_some_and(|e| {
                e.pending_a20_enabled.is_none() && e.handoff_service == 0 && e.event_retry.is_none()
            })
    }

    /// Test-only: the first entry condition (E3-E10) that refused this
    /// turn's admitted block, as `machine_progress` tests them.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cold]
    #[inline(never)]
    pub(super) fn refusal(
        &self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        boundary: &MachineBoundary,
        remaining: u64,
        paged: bool,
        held: bool,
    ) -> usize {
        let execution = self.legacy_execution.as_ref().unwrap();
        let paging = execution.paging.as_deref();
        if boundary.one_step && !held {
            return if boundary.single_step {
                REFUSE_TRAP_FLAG
            } else if self.sti_shadow || self.ss_shadow & SS_HOLD != 0 {
                REFUSE_SHADOW
            } else if boundary.irq_pending {
                REFUSE_IRQ_PENDING
            } else if (self.device_cpu().intr && self.cpu.flags.if_) || self.device_cpu().invalidate
            {
                REFUSE_DEVICE_INTR
            } else if boundary.instruction_retry {
                // An unpaged retry runs its one iteration (`run_dispatch`).
                REFUSE_RETRY
            } else {
                REFUSE_ONE_STEP_OTHER
            };
        }
        if remaining < u64::from(ir.icount) {
            REFUSE_BUDGET
        } else if boundary.instruction_retry
            || execution.event_retry.is_some()
            || self.cpu.mmio_retry_active
        {
            REFUSE_RETRY
        } else if boundary.task_pending {
            REFUSE_TASK
        } else if boundary.pending_io || self.cpu.port_string_in.is_some() {
            REFUSE_PENDING_IO
        } else if vm.mem.fetch_policy.is_some() {
            REFUSE_FETCH_POLICY
        } else if self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK != 0 {
            REFUSE_MXCSR
        } else if self.cpu.rflags_system & (1 << 16) != 0 {
            REFUSE_RF
        } else if !paged {
            unreachable!("an unpaged block refused by no condition")
        } else if !checked_page(&self.cpu, ir) {
            REFUSE_PAGE_CROSSING
        } else if paging.is_none_or(|state| !state.idle()) {
            REFUSE_PAGED_BUSY
        } else {
            REFUSE_PAGED_PROOF
        }
    }
}
