//! The interpreter's half of compiled Machine blocks (decision-29, J1): which
//! instructions a compiled block may complete itself, the checked access its
//! loads and stores call, and the walk of a block's remaining instructions after
//! a compiled block deferred one.
use super::*;

mod far;
pub(crate) use far::far_transfer;

/// An op a compiled Machine block lowers itself (decision-29 §4 condition 1,
/// widened by decision-30 §3). None of them sets an [`Outcome`] field in the
/// interpreter (`plain_outcome` below, asserted in the walk), so an
/// instruction made only of these ops completes with the default outcome in
/// both tiers.
pub(crate) fn lowered_op(op: &IrOp) -> bool {
    let gpr = |reg: &crate::Reg| reg.gpr_slot().is_some();
    let width = |size: &u8| matches!(size, 1 | 2 | 4);
    match op {
        IrOp::ReadReg { reg, .. } => {
            gpr(reg)
                || matches!(
                    reg,
                    crate::Reg::Cs | crate::Reg::Ds | crate::Reg::Es | crate::Reg::Ss
                )
        }
        IrOp::WriteReg { reg, .. } => gpr(reg),
        // MOV r/m, Sreg: the selector, read live (decision-30 §3).
        IrOp::ReadSelector { .. } => true,
        IrOp::Load { size, .. } | IrOp::Store { size, .. } => width(size),
        // A 16-bit SHLD/SHRD count above 16 leaves the result undefined (SDM
        // Vol 2B SHRD, "Operation"); the shared lowering's answer differs from
        // the interpreter's, found by the J1 lockstep, so it stays interpreted.
        IrOp::DoubleShift { size, .. } => *size == 4,
        IrOp::Div { size, .. } => width(size),
        // Decision-30 §3: LEAVE checks and reads the stack before either commit.
        IrOp::Legacy(L::Leave { size }) => matches!(size, 2 | 4),
        IrOp::Add { .. }
        | IrOp::Adc { .. }
        | IrOp::Sub { .. }
        | IrOp::Sbb { .. }
        | IrOp::And { .. }
        | IrOp::Or { .. }
        | IrOp::Xor { .. }
        | IrOp::Shl { .. }
        | IrOp::Shr { .. }
        | IrOp::Sar { .. }
        | IrOp::Rol { .. }
        | IrOp::Ror { .. }
        | IrOp::Rcl { .. }
        | IrOp::Rcr { .. }
        | IrOp::Sext { .. }
        | IrOp::Mul { .. }
        | IrOp::GetCond { .. }
        | IrOp::BitScan { .. }
        | IrOp::Bt { .. }
        | IrOp::Bswap { .. }
        | IrOp::SetCf { .. }
        | IrOp::SetDf { .. }
        | IrOp::Lahf
        | IrOp::Sahf
        | IrOp::Jump { .. }
        | IrOp::Branch { .. } => true,
        IrOp::Legacy(
            L::Flat32Address { .. }
            | L::Checkpoint
            | L::LiveField { .. }
            | L::ReadSelector { .. }
            | L::Loop { .. }
            // Decision-32 §6: the 486 alignment gate, which defers when
            // CR0.AM and EFLAGS.AC are both set.
            | L::I486Gate
            // A stack header (xj-to9.96) lowers to nothing; its sequence is
            // lowered op by op.
            | L::FusedPush32 { .. }
            | L::FusedPop32 { .. },
        ) => true,
        // Decision-32 §6: the live segment check Flat32 leaves on FS and GS
        // operands, inline for its passing subset. An execute check is never
        // lifted as one in Flat32 code.
        IrOp::Legacy(L::Address { access, .. }) => *access != crate::AccessKind::Execute,
        _ => false,
    }
}

/// An op a compiled Machine block of a real-mode Direct context lowers
/// (decision-34 §3, J5d), besides the Flat32 set of [`lowered_op`]: the
/// Direct data gate (`SegLimitCheck`, the model-constant FFFFh limit of
/// `segment_access`'s Direct arm; 80386 PRM §14.1 p. 14-1), the stack
/// gate and address (`DirectStackAddress`, SS.B = 0; 80386 PRM §17.1.3),
/// the fused stack headers and the walk marker, which stand for nothing a
/// compiled block executes, the compact LOOP/JCXZ form, CLI, and IN and
/// OUT (no IOPL test in real mode, SDM Vol 2A IN, "Real-Address Mode
/// Exceptions"). The Flat32 FS/GS check and Flat32 address never occur in
/// a Direct lift; a LOOP whose constant target lies past FFFFh holds the CS
/// limit check (`check_target`) and stays interpreted. A segment load is a
/// shared helper op (`lift::legacy::shared_helper`), so a block holding one
/// takes the ordinary Direct walk, not the Shared one (`direct_block`).
/// On that walk (`shared` false, J5b) a DS, ES, FS or GS load lowers
/// inline (`load_op`), and IN and OUT do not: the ordinary walk ends at a
/// port exit, where the Shared walk serves the port in place.
pub(crate) fn direct_op(op: &IrOp, shared: bool) -> bool {
    match op {
        IrOp::SegLimitCheck { .. } | IrOp::LoopCx { .. } | IrOp::SetIf { value: false } => true,
        IrOp::PortIo { size, .. } => shared && matches!(size, 1 | 2 | 4),
        IrOp::Legacy(L::LoadSegment { .. }) => !shared && load_op(op),
        IrOp::Legacy(
            L::DirectStackAddress { .. } | L::FusedPush { .. } | L::FusedPop { .. } | L::SharedWalk,
        ) => true,
        IrOp::Legacy(
            L::Loop {
                check_target: true, ..
            }
            | L::Address { .. }
            | L::Flat32Address { .. }
            | L::I486Gate,
        ) => false,
        _ => lowered_op(op),
    }
}

/// Whether a block is a real-mode Direct block a compiled Machine block may
/// run (decision-34 §2, J5d): the multi-instruction lift of a Direct
/// context on the 80386 or the Intel486, whose first instruction the
/// lowering completes. Its walk is the Shared one when the block ends in
/// the walk marker (`shared_walk`), else, for a block that holds a shared
/// helper op such as a segment load (J5b), the ordinary Direct walk. The
/// 80286 and the twenty-bit models stay interpreted (decision-23 §8,
/// decision-27 §6).
#[inline]
pub(crate) fn direct_block(ir: &IrBlock) -> bool {
    ir.legacy_context.is_some_and(|c| {
        c.segment_class == crate::SegmentClass::Direct
            && c.regime == crate::MachineRegime::Real
            && c.generation == crate::CpuGeneration::I386
    }) && {
        // A unit whose first instruction it does not complete would
        // defer at its entry on every turn.
        let ops = match ir.ops.first() {
            Some(IrOp::InsnStart { .. }) => &ir.ops[1..],
            _ => &ir.ops[..],
        };
        let end = ops
            .iter()
            .position(|op| matches!(op, IrOp::InsnStart { .. }))
            .unwrap_or(ops.len());
        lowered_direct_instruction(&ops[..end], shared_walk(ir))
            || direct_flag_singleton(ir)
            || ss_load_singleton(ir)
    }
}

/// Decision-39: real mode has no IOPL gate (SDM Vol 2B §4.3 POPF
/// Table 4-20; Vol 2A §3.3 CLI Table 3-7; Vol 2B §4.3 STI Table 4-22).
// Optimization row: direct flag singletons.
#[inline(always)]
fn direct_flag_singleton(ir: &IrBlock) -> bool {
    let ops = if shared_walk(ir) {
        &ir.ops[..ir.ops.len() - 1]
    } else {
        &ir.ops
    };
    ops.last().is_some_and(|op| {
        matches!(
            op,
            IrOp::SetIf { .. } | IrOp::Legacy(L::Flags { size: 2 | 4, .. })
        )
    }) && ir.icount == 1
        && ir.legacy_context.is_some_and(|c| {
            c.segment_class == crate::SegmentClass::Direct
                && c.regime == crate::MachineRegime::Real
                && c.generation == crate::CpuGeneration::I386
        })
        && lowered_instruction(match ops.first() {
            Some(IrOp::InsnStart { .. }) => &ops[1..],
            _ => ops,
        })
}

/// Whether a Direct block takes the Shared walk: its lift ends it in the
/// walk marker (`interp::legacy::BlockWalk::for_ir`).
#[inline(always)]
pub(crate) fn shared_walk(ir: &IrBlock) -> bool {
    matches!(ir.ops.last(), Some(IrOp::Legacy(L::SharedWalk)))
}

/// A DS, ES, FS or GS load a compiled Machine block completes (decision-34
/// §5, J5b; `data_segment_load`): MOV, POP, LDS, LES, LFS or LGS. In
/// protected mode through the load helper (`segment_load`); in real mode
/// and V86 inline, as `reload_real` and `reload_virtual8086` load the
/// cache. SS loads use separate singleton admission (`ss_load_singleton`).
#[inline]
pub(crate) fn load_op(op: &IrOp) -> bool {
    matches!(op, IrOp::Legacy(op) if data_segment_load(op).is_some())
}

/// Decision-34 §7: only canonical paragraph contexts keep a load's chain.
/// A real-mode cache retained from protected mode is Checked, even when
/// its base happens to equal the selector's paragraph (SDM Vol 3B §23.1.1).
pub(crate) fn stable_load_context(context: crate::MachineContext) -> bool {
    matches!(
        (
            context.segment_class,
            context.regime,
            context.paging_enabled
        ),
        (
            crate::SegmentClass::Direct,
            crate::MachineRegime::Real,
            false
        ) | (
            crate::SegmentClass::Checked,
            crate::MachineRegime::Virtual8086,
            true
        )
    )
}

/// MOV/POP data-segment loads. Far-pointer loads also commit a GPR after
/// the cache; POP commits only SP. Those pointer forms keep their boundary.
pub(crate) fn plain_segment_load(ops: &[IrOp]) -> bool {
    let Some(at) = ops.iter().position(load_op) else {
        return false;
    };
    // A far pointer reads its offset and selector separately, including
    // when its GPR destination is SP (which POP also commits).
    ops.iter()
        .filter(|op| matches!(op, IrOp::Load { .. }))
        .count()
        <= 1
        && !ops[at + 1..]
            .iter()
            .any(|op| matches!(op, IrOp::WriteReg { reg, .. } if *reg != crate::Reg::Rsp))
}

#[cfg(any(debug_assertions, test, feature = "test-hooks"))]
pub(crate) fn continuing_loads(ir: &IrBlock, count: u64) -> u64 {
    if !ir.legacy_context.is_some_and(stable_load_context) {
        return 0;
    }
    ir.ops
        .split(|op| matches!(op, IrOp::InsnStart { .. }))
        .filter(|ops| !ops.is_empty())
        .take(count as usize)
        .filter(|ops| plain_segment_load(ops))
        .count() as u64
}

#[cfg(debug_assertions)]
pub(crate) fn assert_canonical_loads(cpu: &CpuState, ir: &IrBlock, count: u64) {
    if continuing_loads(ir, count) == 0 {
        return;
    }
    // SDM Vol 3B §§23.1.1, 23.2: paragraph bases and the fixed V86
    // bounds. Direct's class additionally proves these real-mode caches.
    for (segment, selector) in [
        (SegmentId::Ds, cpu.ds),
        (SegmentId::Es, cpu.es),
        (SegmentId::Fs, cpu.fs),
        (SegmentId::Gs, cpu.gs),
    ] {
        debug_assert_eq!(
            cpu.legacy.segments[segment as usize],
            legacy::SegmentCache {
                base: u32::from(selector) << 4,
                limit: 0xffff,
                attributes: 0x93,
                ..Default::default()
            },
            "a continuing data-segment load keeps the canonical cache"
        );
    }
}

/// Whether instructions `0..count` of `ir` hold a data-segment load: the
/// loads a compiled block completed before it stopped or deferred at
/// instruction `count`, after which the interpreted walk reports a context
/// change (`BlockPass::commit`, `reloaded`). Out of line: only a STOP or a
/// DEFER asks.
#[cold]
#[inline(never)]
pub(crate) fn loads_before(ir: &IrBlock, count: u64) -> bool {
    if count == 0 {
        return false;
    }
    // The markers seen, the first instruction's included where its marker
    // is omitted.
    let mut current = u64::from(!matches!(ir.ops.first(), Some(IrOp::InsnStart { .. })));
    for op in &ir.ops {
        if matches!(op, IrOp::InsnStart { .. }) {
            if current == count {
                return false;
            }
            current += 1;
        } else if load_op(op) {
            return true;
        }
    }
    false
}

/// The IR a compiled unit of the real-mode Direct block `ir` lowers: each
/// instruction with its flag writes moved past its store, as every
/// one-instruction Machine lift has them (`lift::legacy::defer_store_flags`,
/// spec.md §16 fault atomicity), so that a read-modify-write holds no
/// commit before its fallible store (decision-30 §3). The Shared walk
/// interprets the block's own IR, which keeps the lift's order and restores
/// the flags of an instruction that faults (`entry_flags`); both leave the
/// same state.
pub(crate) fn direct_unit_ir(ir: &IrBlock) -> IrBlock {
    let mut tg = crate::ir::TempGen::starting_at(ir.temp_count);
    let mut ops = Vec::with_capacity(ir.ops.len() + 8);
    let mut rest = &ir.ops[..];
    while !rest.is_empty() {
        let end = rest[1..]
            .iter()
            .position(|op| matches!(op, IrOp::InsnStart { .. }))
            .map_or(rest.len(), |at| at + 1);
        let (insn, tail) = rest.split_at(end);
        let (head, body) = match insn.first() {
            Some(op @ IrOp::InsnStart { .. }) => (Some(op), &insn[1..]),
            _ => (None, insn),
        };
        ops.extend(head.cloned());
        let mut body = body.to_vec();
        crate::lift::legacy::defer_store_flags(&mut body, &mut tg);
        ops.append(&mut body);
        rest = tail;
    }
    IrBlock {
        ops,
        temp_count: tg.count(),
        guest_start: ir.guest_start,
        guest_len: ir.guest_len,
        icount: ir.icount,
        mode: ir.mode,
        legacy_context: ir.legacy_context,
        link_exit: ir.link_exit,
    }
}

/// An op a compiled Machine block of a Checked block lowers
/// (decision-34 §3, J5e), besides the Flat32 set of [`lowered_op`]. Every
/// data, stack and code-segment operand of a Checked lift is a live
/// `Address` check (xj-to9.103: the Checked lift bakes no cache), lowered
/// as the interpreter's passing set: `legacy::access` with CR0.PE clear in
/// big real mode (the unusable marker and the whole-operand limit of the
/// live cache, linear = base + offset mod 2^32; SDM Vol 3B §23.1.1,
/// decision-18 §1), `legacy::virtual8086_access` in V86 (offset + size − 1
/// ≤ FFFFh, linear = (selector << 4) + offset; 80386 PRM §15.1.2 p. 15-2).
/// Execute checks included: a near transfer's target is checked against
/// the live CS cache, which the unit's key names. LOOP's checked target
/// lowers with that check before its count commit (SDM Vol 2A LOOP/LOOPcc,
/// "Operation"). In big real mode IN, OUT and CLI lower as in a Direct
/// block (no IOPL test in real mode, SDM Vol 2A IN, "Real-Address Mode
/// Exceptions"). In V86 an IN or OUT carries its I/O permission bitmap
/// test (`Privileged`, never lowered: V86 consults the TSS bitmap and not
/// IOPL, SDM Vol 1 §20.5.2 pp. 20-4-5, 80386 PRM §8.3.2 pp. 8-5-6), and
/// CLI, STI, PUSHF and POPF compile only as paged IOPL-3 singletons
/// (decision-34 §6). An IOPL-sensitive instruction in a multi-instruction
/// block defers, preserving its interpreted walk and device positions.
/// INT n, IRET and port transfers stay interpreted.
/// A DS, ES, FS or GS load lowers inline (J5b, `load_op`): `reload_real`'s
/// base in big real mode, `reload_virtual8086`'s cache in V86.
pub(crate) fn checked_op(op: &IrOp, v86: bool) -> bool {
    match op {
        IrOp::Legacy(L::Address { .. } | L::Loop { .. }) => true,
        IrOp::Legacy(L::LoadSegment { .. }) => load_op(op),
        IrOp::PortIo { size, .. } => !v86 && matches!(size, 1 | 2 | 4),
        IrOp::SetIf { value: false } => !v86,
        IrOp::Legacy(L::Flat32Address { .. } | L::SegmentedAddress { .. } | L::Leave { .. }) => {
            false
        }
        _ => lowered_op(op),
    }
}

/// Whether a block is a Checked block a compiled Machine block may
/// run (decision-34 §2, J5c/J5e): big real mode (CR0.PE clear with a cache kept
/// from protected mode, or a reset fetch) or unpaged V86, on the 80386 or
/// the Intel486, or paged V86, whose first instruction the lowering completes. The
/// dispatcher admits its ordinary Direct or Paged walk, and the paged V86
/// IOPL-3 singletons (`system_singleton`). Other Checked or Protected walks
/// stay interpreted. The 80286 stays interpreted (decision-23 §8).
#[inline]
pub(crate) fn checked_block(ir: &IrBlock) -> bool {
    let Some(c) = ir.legacy_context else {
        return false;
    };
    let v86 = c.regime == crate::MachineRegime::Virtual8086;
    c.segment_class == crate::SegmentClass::Checked
        && (v86 || c.regime == crate::MachineRegime::Real)
        && c.generation == crate::CpuGeneration::I386
        && (!c.paging_enabled || v86)
        && {
            let ops = match ir.ops.first() {
                Some(IrOp::InsnStart { .. }) => &ir.ops[1..],
                _ => &ir.ops[..],
            };
            let end = ops
                .iter()
                .position(|op| matches!(op, IrOp::InsnStart { .. }))
                .unwrap_or(ops.len());
            lowered_checked_instruction(&ops[..end], v86)
                || v86 && c.paging_enabled && system_singleton(ir)
        }
}

/// An op a compiled Machine block of a protected-mode Segmented block lowers
/// (decision-34 §3, J5a), besides the Flat32 set of [`lowered_op`]. Every
/// data and stack operand, the IR's baked `SegmentedAddress` and the live
/// `Address` alike, is checked against the live descriptor cache as
/// `legacy::access` checks it (unusable, type rights for the access,
/// expand-up and expand-down limits with the B-bit upper bound; SDM Vol 3A
/// §§3.4.5.1, 6.3-6.4 pp. 3-13, 6-4-6-5; 80386 PRM §§6.3.1.1-6.3.1.2 pp.
/// 6-3-6-5): one unit serves every data segment the code runs under (Q1). A
/// CS operand (a near transfer's execute check, a CS-override read) uses the
/// lift's baked CS proof, which the unit's key names (`code_segment`, Q2).
/// A taken Jcc and LOOP's checked target are checked against the live CS
/// limit, LOOP's before its count commit (SDM Vol 2A Jcc and LOOP/LOOPcc,
/// "Operation"). A DS, ES, FS or GS load goes through the load helper
/// (§5, J5b, `load_op`). IN, OUT, CLI, STI, PUSHF, POPF and strings are
/// outside the ordinary walk of protected-mode code, so none occurs here.
pub(crate) fn segmented_op(op: &IrOp) -> bool {
    match op {
        IrOp::Legacy(L::Address { .. } | L::SegmentedAddress { .. } | L::Loop { .. }) => true,
        IrOp::Legacy(L::LoadSegment { .. }) => load_op(op),
        op if far_op(op) => true,
        IrOp::Legacy(L::Flat32Address { .. }) => false,
        _ => lowered_op(op),
    }
}

/// Same-level far CALL and RETF are terminating helper operations.
#[inline(always)]
pub(crate) fn far_op(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Legacy(
            L::Transfer {
                cs: Some(_),
                size: 2 | 4,
                return_ip: Some(_),
                ..
            } | L::Return {
                far: true,
                size: 2 | 4,
                ..
            }
        )
    )
}

pub(crate) fn far_block(ir: &IrBlock) -> bool {
    ir.icount == 1 && ir.ops.last().is_some_and(far_op) && segmented_block(ir)
}

/// Whether a block is a protected-mode Segmented block a compiled Machine
/// block may run (decision-34 §2, J5a): CS.D 0 or 1, paged or not, on the
/// 80386 or the Intel486, at CPL 0 or 3, whose first instruction the
/// lowering completes. The dispatcher admits it on its ordinary walk
/// (unpaged `BlockWalk::Direct`, paged `BlockWalk::Paged`). The 80286 stays
/// interpreted (decision-23 §8, Q7), and so do CPL 1 and 2 (Q6).
#[inline(never)]
pub(crate) fn segmented_block(ir: &IrBlock) -> bool {
    let Some(c) = ir.legacy_context else {
        return false;
    };
    c.segment_class == crate::SegmentClass::Segmented
        && c.regime == crate::MachineRegime::Protected
        && c.generation == crate::CpuGeneration::I386
        && (c.cpl == 0 || c.cpl == 3)
        && {
            if string_singleton(ir) {
                return true;
            }
            let ops = match ir.ops.first() {
                Some(IrOp::InsnStart { .. }) => &ir.ops[1..],
                _ => &ir.ops[..],
            };
            let end = ops
                .iter()
                .position(|op| matches!(op, IrOp::InsnStart { .. }))
                .unwrap_or(ops.len());
            lowered_segmented_instruction(&ops[..end]) || flag_or_ss_singleton(ir)
        }
}

/// An op a compiled Machine block lowers only as the one instruction of a
/// singleton block outside the ordinary walk (`system_singleton`, xj-to9.79):
/// the IOPL test of CLI, STI, IN and OUT, read live (decision-30 §7); CLI and
/// STI; IN and OUT, served by an in-process device in the block or deferred;
/// PUSHF and POPF. Each can end its block's turn in a way the ordinary walk's
/// ops cannot (a port exit, the STI shadow, an IF or IOPL change), so they
/// stay out of `lowered_op`, whose ops leave the default outcome.
pub(crate) fn system_op(op: &IrOp) -> bool {
    use crate::legacy::PrivilegeCheck;
    match op {
        IrOp::Legacy(L::Privileged { kind }) => {
            matches!(kind, PrivilegeCheck::Iopl | PrivilegeCheck::IoPort { .. })
        }
        IrOp::SetIf { .. } => true,
        IrOp::PortIo { size, .. } => matches!(size, 1 | 2 | 4),
        IrOp::Legacy(L::Flags { size, .. }) => matches!(size, 2 | 4),
        _ => false,
    }
}

/// Decision-40: SS completion stays outside the ordinary walk. MOV/POP
/// report inhibition; LSS does not (SDM Vol 3A §7.8.3).
// Optimization row: compiled SS loads.
#[inline(always)]
pub(crate) fn ss_load_singleton(ir: &IrBlock) -> bool {
    ss_load_tail(&ir.ops)
        && ir.icount == 1
        && ir.legacy_context.is_some_and(|c| {
            let ops = match ir.ops.first() {
                Some(IrOp::InsnStart { .. }) => &ir.ops[1..],
                _ => &ir.ops,
            };
            ss_load_instruction(ops, c)
        })
}

#[inline(always)]
fn ss_load_tail(ops: &[IrOp]) -> bool {
    let op = match ops {
        [.., op, IrOp::WriteReg { .. }] => Some(op),
        _ => ops.last(),
    };
    matches!(
        op,
        Some(IrOp::Legacy(L::LoadSegment {
            segment: SegmentId::Ss,
            ..
        }))
    )
}

pub(crate) fn ss_load_instruction(ops: &[IrOp], c: crate::MachineContext) -> bool {
    if !ss_load_tail(ops) || c.generation != crate::CpuGeneration::I386 || !matches!(c.cpl, 0 | 3) {
        return false;
    }
    let direct =
        c.segment_class == crate::SegmentClass::Direct && c.regime == crate::MachineRegime::Real;
    let segmented = c.segment_class == crate::SegmentClass::Segmented
        && c.regime == crate::MachineRegime::Protected;
    (direct || segmented)
        && lowered_instruction_with(ops, |op| {
            matches!(
                op,
                IrOp::Legacy(L::LoadSegment {
                    segment: SegmentId::Ss,
                    ..
                })
            ) || if direct {
                direct_op(op, false)
            } else {
                segmented_op(op)
            }
        })
}

// Share the opcode test with flag admission on non-SS singleton turns.
#[inline(always)]
fn flag_or_ss_singleton(ir: &IrBlock) -> bool {
    match ir.ops.as_slice() {
        [.., IrOp::SetIf { .. } | IrOp::Legacy(L::Flags { .. })] => segmented_flag_singleton(ir),
        [.., IrOp::Legacy(L::LoadSegment {
            segment: SegmentId::Ss,
            ..
        })]
        | [.., IrOp::Legacy(L::LoadSegment {
            segment: SegmentId::Ss,
            ..
        }), IrOp::WriteReg { .. }] => ss_load_singleton(ir),
        _ => false,
    }
}

/// Flag completion stays outside the Segmented ordinary walk.
/// SDM Vol 2A §3.3 CLI; Vol 2B §4.3 PUSHF, POPF, STI.
// Optimization row: segmented flag singletons.
#[inline(always)]
fn segmented_flag_singleton(ir: &IrBlock) -> bool {
    ir.ops.last().is_some_and(|op| {
        matches!(
            op,
            IrOp::SetIf { .. } | IrOp::Legacy(L::Flags { size: 2 | 4, .. })
        )
    }) && ir.icount == 1
        && ir.legacy_context.is_some_and(|c| {
            c.segment_class == crate::SegmentClass::Segmented
                && c.regime == crate::MachineRegime::Protected
                && c.generation == crate::CpuGeneration::I386
                && matches!(c.cpl, 0 | 3)
        })
        && lowered_instruction(match ir.ops.first() {
            Some(IrOp::InsnStart { .. }) => &ir.ops[1..],
            _ => &ir.ops,
        })
}

/// Whether a block outside the ordinary walk is one instruction a compiled
/// Machine block completes: CLI, STI, IN, OUT, PUSHF or POPF of Flat32
/// protected-mode code, or CLI, STI, PUSHF or POPF of paged V86 code
/// (decision-34 §6), under the compiled-fallibility rule. PUSHF and POPF only at CPL 0 with a 32-bit stack: their stack
/// operand is `SS:ESP` with SS flat (`SegmentClass::Flat32`), and at CPL 0
/// no alignment check applies (SDM Vol 3A §7.15, Event 17, p. 7-53).
/// V86 uses live SS and the lifted alignment gate, before its stack access.
/// Segmented flag singletons also use live SS, under the same fallibility rule.
pub(crate) fn system_singleton(ir: &IrBlock) -> bool {
    let Some(context) = ir.legacy_context else {
        return false;
    };
    let v86 = context.regime == crate::MachineRegime::Virtual8086
        && context.paging_enabled
        && context.generation == crate::CpuGeneration::I386;
    if ir.icount != 1
        || !(v86
            || context.segment_class == crate::SegmentClass::Flat32
                && context.regime == crate::MachineRegime::Protected)
    {
        return flag_or_ss_singleton(ir);
    }
    let ops = match ir.ops.first() {
        Some(IrOp::InsnStart { .. }) => &ir.ops[1..],
        _ => &ir.ops[..],
    };
    let stack = v86 || context.cpl == 0 && context.stack_address_bits == 32;
    if v86 {
        return ops.iter().any(|op| {
            matches!(
                op,
                IrOp::Legacy(L::Privileged {
                    kind: legacy::PrivilegeCheck::Iopl
                })
            )
        }) && lowered_instruction(ops);
    }
    ops.iter().any(system_op)
        && ops
            .iter()
            .all(|op| !matches!(op, IrOp::Legacy(L::Flags { .. })) || stack)
        && lowered_instruction(ops)
}

/// Whether a `system_singleton` block's instruction completes in compiled
/// code now, so that entering it does not end in a defer: CPL <= IOPL, read
/// live, for its privilege test (`privilege::check`), and for IN or OUT, a
/// port `served` names (the run's armed in-block hook and the device table).
/// Only a POPF changes IOPL, and it ends its turn (`RET_MACHINE_BOUNDARY`),
/// so the test holds for a chain the block starts.
pub(crate) fn system_entry(
    ir: &IrBlock,
    cpu: &CpuState,
    served: impl FnOnce(u16, u8) -> bool,
) -> bool {
    use crate::legacy::PrivilegeCheck;
    let iopl = ((cpu.rflags_system >> 12) & 3) as u8;
    match ir.ops.iter().find_map(|op| match op {
        IrOp::Legacy(L::Privileged { kind }) => Some(*kind),
        _ => None,
    }) {
        None => true,
        Some(_) if cpu.legacy.cpl > iopl => false,
        Some(PrivilegeCheck::IoPort { port, size }) => {
            served(port.map_or(cpu.gpr[RDX] as u16, u16::from), size)
        }
        Some(_) => true,
    }
}

/// A string op completed by the singleton helper. Segment checks and
/// operand accesses remain ordered as in the interpreted element.
pub(crate) fn string_op(op: &IrOp) -> bool {
    use crate::ir::{RepKind, StrOp};
    matches!(
        op,
        IrOp::Legacy(L::String {
            kind: StrOp::Movs | StrOp::Stos | StrOp::Lods | StrOp::Cmps | StrOp::Scas,
            elem: 1 | 2 | 4,
            rep: RepKind::None | RepKind::Rep | RepKind::Repe | RepKind::Repne,
            address_bits: 16 | 32,
            ..
        })
    )
}

/// Whether a block outside the ordinary walk is one string instruction a
/// compiled Machine block runs: Flat32, or paged Segmented protected code,
/// at a CPL the dispatcher admits.
/// The lifter ends a string's block with its op, so every other block is
/// refused at its last op, before any scan.
#[inline]
pub(crate) fn string_singleton(ir: &IrBlock) -> bool {
    if !ir.ops.last().is_some_and(string_op) {
        return false;
    }
    let Some(context) = ir.legacy_context else {
        return false;
    };
    if ir.icount != 1
        || !(context.segment_class == crate::SegmentClass::Flat32
            || context.paging_enabled && context.segment_class == crate::SegmentClass::Segmented)
        || context.regime != crate::MachineRegime::Protected
    {
        return false;
    }
    let ops = match ir.ops.first() {
        Some(IrOp::InsnStart { .. }) => &ir.ops[1..],
        _ => &ir.ops[..],
    };
    lowered_instruction(ops)
}

/// The string shape a compiled block passes the string helper
/// (`jit_abi::machine::machine_string`). Existing fields retain their bit
/// positions; comparisons, address width and source segment use new bits.
pub(crate) fn string_meta(op: &IrOp) -> Option<u64> {
    use crate::ir::{RepKind, StrOp};
    if !string_op(op) {
        return None;
    }
    let IrOp::Legacy(L::String {
        kind,
        elem,
        rep,
        address_bits,
        source,
    }) = op
    else {
        return None;
    };
    let kind = match kind {
        StrOp::Movs => 0,
        StrOp::Stos => 1,
        StrOp::Lods => 2,
        StrOp::Cmps => 3,
        StrOp::Scas => 4,
        _ => unreachable!(),
    };
    let repeat = match rep {
        RepKind::None => 0,
        RepKind::Rep => 1,
        RepKind::Repe => 2,
        RepKind::Repne => 3,
    };
    Some(
        kind | (u64::from(*elem) << 8)
            | (repeat << 16)
            | (u64::from(*address_bits == 16) << 18)
            | ((*source as u64) << 19),
    )
}

/// Share the interpreted element's segment checks and arithmetic flags.
pub(crate) fn string_address(
    cpu: &CpuState,
    segmented: bool,
    segment: crate::legacy::SegmentId,
    offset: u64,
    elem: u8,
    write: bool,
) -> Option<u64> {
    let access = if write {
        crate::AccessKind::Write
    } else {
        crate::AccessKind::Read
    };
    if segmented
        || matches!(
            segment,
            crate::legacy::SegmentId::Fs | crate::legacy::SegmentId::Gs
        )
    {
        legacy::access(
            cpu,
            crate::CpuGeneration::I386,
            segment,
            offset,
            elem,
            access,
        )
        .ok()
    } else {
        super::flat32_address(cpu, segment, offset, elem, access).ok()
    }
}

pub(crate) fn string_compare(cpu: &mut CpuState, lhs: u64, rhs: u64, elem: u8) {
    super::apply(
        &mut cpu.flags,
        crate::ir::FlagMask::ALL,
        &super::alu_sub(lhs, rhs, 0, elem),
    );
}

/// Whether a block takes the ordinary Flat32 walk (`flat32_ordinary`).
pub(crate) fn ordinary_walk(ir: &IrBlock) -> bool {
    flat32_ordinary(ir)
}

/// Whether an op keeps its block off the ordinary Flat32 walk
/// (`flat32_ordinary`), for the refusal census.
#[cfg_attr(not(any(test, feature = "test-hooks")), allow(dead_code))]
pub(crate) fn outside_ordinary_walk(op: &IrOp) -> bool {
    match op {
        IrOp::Legacy(op) => !flat32_ordinary_op(op),
        op => !supported(op),
    }
}

/// A port access the compiled block could not complete in place (decision-32
/// §9 done-when 1, the DEFER census).
#[inline(always)]
pub(crate) fn note_device_defer() {
    note_cause(|| CAUSE_DEVICE);
}

/// The PUSHF image at the 80386 and later: SDM Vol 2B §4.3 PUSHF, the pushed
/// RF and VM bits are zero.
pub(crate) fn pushf_image(cpu: &CpuState) -> u32 {
    legacy::flags_image(cpu, crate::CpuGeneration::I386) & !0x30000
}

/// What a compiled POPF does after its stack read of `image` (`size` bytes):
/// the interpreter's flag load (`L::Flags`, `privilege::load_flags`, SDM Vol
/// 2B §4.3 POPF). Returns 0 when the next boundary decides as before, or the
/// `RET_MACHINE_BOUNDARY` bits plus `BOUNDARY` when the load set IF, changed
/// any system flag (TF, IOPL, NT, AC, ID) or must report a context change.
pub(crate) fn popf(cpu: &mut CpuState, image: u32, size: u8) -> u64 {
    use crate::jit_abi::machine::{BOUNDARY, BOUNDARY_CONTEXT};
    let mut image = image;
    if size == 2 {
        image |= cpu.rflags_system as u32 & cpu.machine_flags_mask;
    }
    let before = cpu.rflags_system;
    let interrupts = cpu.flags.if_;
    let loaded = privilege::load_flags(cpu, crate::CpuGeneration::I386, image);
    debug_assert!(loaded.is_ok(), "an admitted flag load cannot fault");
    let changed = before ^ cpu.rflags_system;
    let context = if changed & 0x7000 != 0 {
        BOUNDARY_CONTEXT
    } else {
        0
    };
    if changed != 0 || (cpu.flags.if_ && !interrupts) {
        BOUNDARY | context
    } else {
        0
    }
}

/// Whether a lowered op can end its instruction with a defer in compiled code
/// (decision-30 §3): an access, the 4 GiB operand check, a divide error. A
/// Flat32 jump, branch or loop cannot fail: its target is masked to the
/// operand size and CS's limit is 0xFFFFFFFF. In a Checked or Segmented
/// block (J5e, J5a) a taken Jcc or a checked LOOP target is checked against
/// the CS limit. A protected-mode segment load's helper may defer (J5b).
fn fallible(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::Load { .. }
            | IrOp::Store { .. }
            | IrOp::Div { .. }
            | IrOp::SegLimitCheck { .. }
            | IrOp::Branch { .. }
            | IrOp::Legacy(
                L::Flat32Address { .. }
                    | L::Address { .. }
                    | L::SegmentedAddress { .. }
                    | L::I486Gate
                    | L::Privileged { .. }
                    | L::Flags { .. }
                    | L::DirectStackAddress { .. }
                    | L::Loop {
                        check_target: true,
                        ..
                    }
                    | L::LoadSegment { .. }
                    | L::Leave { .. }
                    | L::Transfer { cs: Some(_), .. }
                    | L::Return { far: true, .. }
            )
            | IrOp::PortIo { .. }
    ) || string_op(op)
}

/// Whether a lowered op changes architectural state: registers, flags,
/// memory or RIP. The rest write temporaries only.
fn commits(op: &IrOp) -> bool {
    use crate::ir::FlagMask;
    match op {
        IrOp::ReadReg { .. }
        | IrOp::ReadSelector { .. }
        | IrOp::Load { .. }
        | IrOp::Div { .. }
        | IrOp::Sext { .. }
        | IrOp::GetCond { .. }
        | IrOp::Bswap { .. }
        | IrOp::SegLimitCheck { .. }
        | IrOp::Legacy(
            L::Flat32Address { .. }
            | L::Address { .. }
            | L::SegmentedAddress { .. }
            | L::I486Gate
            | L::Checkpoint
            | L::LiveField { .. }
            | L::ReadSelector { .. }
            | L::Privileged { .. }
            | L::DirectStackAddress { .. }
            | L::FusedPush { .. }
            | L::FusedPop { .. }
            | L::FusedPush32 { .. }
            | L::FusedPop32 { .. }
            | L::SharedWalk,
        ) => false,
        IrOp::Add { set_flags, .. }
        | IrOp::Adc { set_flags, .. }
        | IrOp::Sub { set_flags, .. }
        | IrOp::Sbb { set_flags, .. }
        | IrOp::And { set_flags, .. }
        | IrOp::Or { set_flags, .. }
        | IrOp::Xor { set_flags, .. }
        | IrOp::Shl { set_flags, .. }
        | IrOp::Shr { set_flags, .. }
        | IrOp::Sar { set_flags, .. }
        | IrOp::Rol { set_flags, .. }
        | IrOp::Ror { set_flags, .. }
        | IrOp::Rcl { set_flags, .. }
        | IrOp::Rcr { set_flags, .. }
        | IrOp::DoubleShift { set_flags, .. }
        | IrOp::Mul { set_flags, .. } => *set_flags != FlagMask::NONE,
        _ => true,
    }
}

/// Whether a compiled block completes this instruction itself, given its ops
/// after the `InsnStart` marker (decision-30 §3, the compiled-fallibility
/// rule): every op lowered, no commit before an op that can defer, and at
/// most one store. A deferred instruction has then committed nothing when
/// the interpreter re-executes it, so its `Checkpoint`, if any, is not
/// needed by the compiled code.
/// A Flat32 block's DS, ES, FS and GS loads go through the load helper
/// (decision-34 §5, J5b, `load_op`).
pub(crate) fn lowered_instruction(ops: &[IrOp]) -> bool {
    lowered_instruction_with(ops, |op| {
        lowered_op(op) || system_op(op) || string_op(op) || load_op(op)
    })
}

/// [`lowered_instruction`] for an instruction of a real-mode Direct block
/// (`direct_block`) on the Shared walk or not: its ops are [`direct_op`]s,
/// under the same rule.
pub(crate) fn lowered_direct_instruction(ops: &[IrOp], shared: bool) -> bool {
    lowered_instruction_with(ops, |op| direct_op(op, shared))
}

/// [`lowered_instruction`] for an ordinary instruction of a Checked block
/// (`checked_block`), including paged V86: its ops are [`checked_op`]s,
/// under the same rule. Paged V86 flag singletons use [`lowered_instruction`].
pub(crate) fn lowered_checked_instruction(ops: &[IrOp], v86: bool) -> bool {
    lowered_instruction_with(ops, |op| checked_op(op, v86))
}

/// [`lowered_instruction`] for an instruction of a protected-mode Segmented
/// block (`segmented_block`): its ops are [`segmented_op`]s, under the same
/// rule.
pub(crate) fn lowered_segmented_instruction(ops: &[IrOp]) -> bool {
    lowered_instruction_with(ops, segmented_op)
}

fn lowered_instruction_with(ops: &[IrOp], lowered: impl Fn(&IrOp) -> bool) -> bool {
    let mut committed = false;
    let mut stored = false;
    for op in ops {
        if !lowered(op) || (committed && fallible(op)) {
            return false;
        }
        if matches!(op, IrOp::Store { .. }) {
            if stored {
                return false;
            }
            stored = true;
        }
        committed |= commits(op);
    }
    true
}

/// The outcome an instruction made only of lowered ops leaves.
pub(super) fn plain_outcome(outcome: &Outcome) -> bool {
    outcome.exit.is_none()
        && !outcome.context_changed
        && !outcome.translations_invalidated
        && !outcome.arm_sti
        && outcome.arm_ss == 0
        && !outcome.suppress_debug
        && !outcome.preserve_rf
        && !outcome.software_interrupt
}

/// Why a compiled access or check deferred (decision-32 §9 done-when 1, the
/// DEFER census), indexed as `MachineJitCounters::DEFER_CAUSE_NAMES`.
#[cfg_attr(not(any(test, feature = "test-hooks")), allow(dead_code))]
pub(crate) const CAUSE_TLB_MISS: u8 = 0;
#[cfg_attr(not(any(test, feature = "test-hooks")), allow(dead_code))]
pub(crate) const CAUSE_RIGHTS: u8 = 1;
#[cfg_attr(not(any(test, feature = "test-hooks")), allow(dead_code))]
pub(crate) const CAUSE_CLEAN_WRITE: u8 = 2;
#[cfg_attr(not(any(test, feature = "test-hooks")), allow(dead_code))]
pub(crate) const CAUSE_PAGE_CROSSING: u8 = 3;
pub(crate) const CAUSE_DEVICE: u8 = 4;
#[cfg_attr(not(any(test, feature = "test-hooks")), allow(dead_code))]
pub(crate) const CAUSE_AC_GATE: u8 = 5;
#[cfg_attr(not(any(test, feature = "test-hooks")), allow(dead_code))]
pub(crate) const CAUSE_SEGMENT: u8 = 6;
#[cfg_attr(not(any(test, feature = "test-hooks")), allow(dead_code))]
pub(crate) const CAUSE_OTHER: u8 = 7;
/// Decision-34 §5 (J5b): a segment load the helper did not complete,
/// because its descriptor is not readable without a walk (a TLB miss, a
/// page crossing, a device or hole), the load faults (a selector outside
/// its table, the type, RPL/DPL or present test), its descriptor's A bit
/// is clear, or a Flat32 block's DS or ES load leaves the class.
pub(crate) const CAUSE_LOAD_DESCRIPTOR: u8 = 8;
pub(crate) const CAUSE_LOAD_FAULT: u8 = 9;
pub(crate) const CAUSE_LOAD_ACCESSED: u8 = 10;
pub(crate) const CAUSE_LOAD_FLAT: u8 = 11;
pub(crate) const CAUSES: usize = 12;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// The cause of the access helper's last defer on this thread.
    static DEFER_CAUSE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Record `cause` as the defer's, over any an inner access noted.
#[inline(always)]
fn set_cause(cause: u8) {
    #[cfg(any(test, feature = "test-hooks"))]
    DEFER_CAUSE.with(|c| c.set(Some(cause)));
    #[cfg(not(any(test, feature = "test-hooks")))]
    let _ = cause;
}

#[inline(always)]
fn note_cause(cause: impl FnOnce() -> u8) {
    #[cfg(any(test, feature = "test-hooks"))]
    DEFER_CAUSE.with(|c| {
        if c.get().is_none() {
            c.set(Some(cause()));
        }
    });
    #[cfg(not(any(test, feature = "test-hooks")))]
    let _ = cause;
}

/// The cause of a run-time defer at instruction `ordinal` of `ir`: the
/// helper's, or for an inline check, the check the instruction holds.
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn take_defer_cause(ir: &IrBlock, ordinal: u64, cpu: &CpuState) -> u8 {
    if let Some(cause) = DEFER_CAUSE.with(|c| c.take()) {
        return cause;
    }
    let from = instruction_op(ir, ordinal) + 1;
    let ops = &ir.ops[from..];
    let ops = &ops[..ops
        .iter()
        .position(|op| matches!(op, IrOp::InsnStart { .. }))
        .unwrap_or(ops.len())];
    if ops.iter().any(|op| matches!(op, IrOp::Legacy(L::I486Gate))) && alignment_regime(cpu) {
        CAUSE_AC_GATE
    } else if ops.iter().any(|op| {
        matches!(
            op,
            IrOp::Legacy(L::Address { .. } | L::SegmentedAddress { .. } | L::Leave { .. })
        )
    }) {
        CAUSE_SEGMENT
    } else {
        CAUSE_OTHER
    }
}

/// What the compiled access helper reports.
pub(crate) enum Access {
    /// The access completed; a read's value.
    Done(u64),
    /// A device served in process completed it; a read's value. The page
    /// is not RAM or ROM, so the helper fills no view slot for it.
    Served(u64),
    /// Nothing happened: the interpreter re-executes the instruction.
    Defer,
}

/// The J1 compiled access (decision-29 §4, "Access helper"): the walk's own
/// unpaged `read`/`write` over `LegacyAccess`, for a transfer whose every bus
/// part is RAM (or ROM, for a read), and for a store, one bus part in a VM
/// without host-fault recovery. Anything else (a device, a hole, a ROM write,
/// a store split across bus parts) is
/// refused before any effect, so the interpreter's re-execution produces the
/// exit, the retry ledger and the fault itself, and a deferred instruction
/// has written nothing.
///
/// `ip` is the instruction's own IP, which the in-block device path reports,
/// with `linear`, the access's linear address when paging is on (the address
/// the paged exit path reports, `Vcpu::pending_mmio_linear_address`).
/// The helper runs with `cpu.rip` at the block's start, not at the
/// instruction: the walk's `read`/`write` key their MMIO retry ledger by RIP,
/// so the entry contract (E5) guarantees there is no ledger to consult.
/// Without `devices` (a string element, xj-to9.76) a device defers as well:
/// the interpreter's walk of the element issues its exit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn access(
    cpu: &mut CpuState,
    memory: &Memory,
    mask: u32,
    routed: bool,
    order: u8,
    addr: u64,
    size: u8,
    store: Option<u64>,
    ip: u64,
    linear: Option<u32>,
    devices: bool,
) -> Access {
    debug_assert!(
        !cpu.mmio_retry_active
            && cpu.mmio_parts_len == 0
            && cpu.pending_mmio.is_none()
            && !cpu.pending_mmio_write
            && cpu.pending_port_in.is_none(),
        "a compiled Machine access with transfer retry state"
    );
    let ok = |kind| match kind {
        Ok(crate::RegionKind::Ram) => true,
        Ok(crate::RegionKind::Rom) => store.is_none(),
        _ => false,
    };
    let (physical, part) = legacy::physical_span(cpu, mask, addr, size);
    let kind = memory.region_kind(physical, part);
    if !ok(kind) {
        // Decision-30 §4: a whole transfer to a device served in process
        // completes here when the decision-28 in-block contract allows it;
        // any other result stays in the run's ledger, and the defer's
        // re-execution settles it without calling the handler again. Only a
        // Trap page's transfer reaches a device: under a registration whose
        // page is now ROM or unmapped, the re-execution discards the store
        // (`RegionKind::Rom`) or reports the miss, and calls no handler.
        if part == size && !routed && devices && kind == Ok(crate::RegionKind::Trap) {
            if let Some(value) = crate::vm::device::in_block_access(
                std::ptr::null(),
                ip,
                store.is_some(),
                physical,
                size,
                store.unwrap_or(0),
                linear,
            ) {
                return Access::Served(value);
            }
        }
        note_cause(|| CAUSE_DEVICE);
        return Access::Defer;
    }
    // A store in a VM with host-fault recovery could fault part-way through
    // its raw write; it defers, so no store is ever committed twice.
    if store.is_some() && routed {
        return Access::Defer;
    }
    if part != size {
        if store.is_some() {
            return Access::Defer;
        }
        let next = u64::from((addr as u32).wrapping_add(u32::from(part)));
        let (physical, rest) = legacy::physical_span(cpu, mask, next, size - part);
        if rest != size - part || !ok(memory.region_kind(physical, rest)) {
            return Access::Defer;
        }
    }
    macro_rules! go {
        ($routed:literal, $order:literal) => {{
            let mem = LegacyAccess::<$routed, $order>::new(memory, mask);
            match store {
                Some(value) => write_slow(cpu, &mem, addr, size, value).map(|()| 0),
                None => read_slow(cpu, &mem, addr, size),
            }
        }};
    }
    let result = match (routed, order) {
        (false, 0) => go!(false, 0),
        (false, 1) => go!(false, 1),
        (false, _) => go!(false, 2),
        (true, 0) => go!(true, 0),
        (true, 1) => go!(true, 1),
        (true, _) => go!(true, 2),
    };
    // Only a host protection fault (`MemTrap::HostFault`) can still refuse a RAM
    // or ROM part, and only a read can reach one: stores defer in VMs with
    // host-fault recovery, and without it a host fault is not recoverable. A
    // refused read has no effect but RIP (`trap_out`), which the defer exit
    // overwrites; the re-execution faults itself.
    debug_assert!(
        result.is_ok() || (routed && store.is_none()),
        "a preflighted RAM or ROM access trapped: {result:?}"
    );
    result.map_or(Access::Defer, Access::Done)
}

/// The paged compiled access (decision-32 §3, the miss helper with PG = 1):
/// a translation the TLB already holds for this CPL, with D set for a write
/// (`paging::compiled_translation`), then J1's access of the physical
/// address it names, whose bus gate is A20 alone (paging design §3.6). A TLB
/// miss, a right the entry lacks, a clean page's first write and a page
/// crossing defer before any effect: the interpreter's re-execution walks,
/// sets A and D in its own order and raises the #PF.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paged_access(
    cpu: &mut CpuState,
    memory: &Memory,
    tlb: &std::cell::RefCell<paging::Tlb>,
    routed: bool,
    order: u8,
    addr: u64,
    size: u8,
    store: Option<u64>,
    ip: u64,
    devices: bool,
) -> Access {
    let Some(physical) =
        paging::compiled_translation(cpu, &tlb.borrow(), addr, size, store.is_some())
    else {
        note_cause(|| paging::compiled_refusal(cpu, &tlb.borrow(), addr, size, store.is_some()));
        return Access::Defer;
    };
    access(
        cpu,
        memory,
        u32::MAX,
        routed,
        order,
        u64::from(physical),
        size,
        store,
        ip,
        Some(addr as u32),
        devices,
    )
}

/// A doubleword of a descriptor table at `linear`, read for a compiled
/// segment load (`segment_load`) as `descriptor_at` reads it, but only
/// where that needs no walk: unpaged, J1's access of RAM or ROM (A20 and
/// the bus mask applied); paged (`tlb`), through an existing TLB entry of
/// its page, which grants the implicit supervisor read at any CPL
/// (`paging::compiled_system_translation`), then the frame's RAM or ROM.
/// `None` has had no effect.
#[allow(clippy::too_many_arguments)]
pub(crate) fn system_read(
    cpu: &mut CpuState,
    memory: &Memory,
    tlb: Option<&std::cell::RefCell<paging::Tlb>>,
    mask: u32,
    routed: bool,
    order: u8,
    linear: u32,
) -> Option<u32> {
    let ip = cpu.rip;
    let done = match tlb {
        None => access(
            cpu,
            memory,
            mask,
            routed,
            order,
            u64::from(linear),
            4,
            None,
            ip,
            None,
            false,
        ),
        Some(tlb) => {
            let physical = paging::compiled_system_translation(cpu, &tlb.borrow(), linear, 4)?;
            access(
                cpu,
                memory,
                u32::MAX,
                routed,
                order,
                u64::from(physical),
                4,
                None,
                ip,
                Some(linear),
                false,
            )
        }
    };
    match done {
        Access::Done(value) => Some(value as u32),
        Access::Served(_) | Access::Defer => None,
    }
}

/// The compiled data or SS load of protected-mode code (decisions 34/40,
/// J5b): `load_segment`'s checks (`protected_load`), with an effect
/// gate. A null data selector loads the unusable cache. Otherwise the
/// descriptor's two doublewords are read by `read`, which reads only where
/// no walk is needed (`system_read`, or the compiled view of a page it
/// read before) and has no effect when it refuses. The type, RPL/DPL and
/// present tests must pass, and the descriptor's A bit must be set, so that
/// `accessed` has nothing to write (SDM Vol 3A §3.4.5.1 p. 3-13). In a
/// Flat32 block (`flat`) a DS or ES load must keep its cache flat
/// (`legacy::flat32_cache`), as the interpreted walk requires to go on
/// (`reload_continues`). Then the selector and the cache are written as
/// `install` writes them, and the result is true. Anything else returns
/// false having written nothing: the block defers the instruction, and the
/// interpreter raises #GP(selector), #NP(selector) or #PF, walks, or sets
/// A. A guest that edits the descriptor afterwards keeps the loaded cache
/// in both tiers (SDM Vol 3A §3.4.3 p. 3-8).
pub(crate) fn segment_load(
    cpu: &mut CpuState,
    segment: SegmentId,
    value: u16,
    flat: bool,
    read: impl FnMut(&mut CpuState, u32) -> Option<u32>,
) -> bool {
    segment_load_observed(cpu, segment, value, flat, read, |_, _, _| {})
}

/// The same load, with its committing cache available before installation.
#[inline(always)]
pub(crate) fn segment_load_observed(
    cpu: &mut CpuState,
    segment: SegmentId,
    value: u16,
    flat: bool,
    mut read: impl FnMut(&mut CpuState, u32) -> Option<u32>,
    observe: impl FnOnce(&CpuState, SegmentId, &legacy::SegmentCache),
) -> bool {
    debug_assert!(
        cpu.legacy.cr0 & 1 != 0 && segment != SegmentId::Cs,
        "a compiled protected-mode segment load"
    );
    let generation = crate::CpuGeneration::I386;
    let loaded = protected_load(
        cpu,
        segment,
        value,
        |cpu| {
            let address = descriptor_address(cpu, value, generation).ok_or(CAUSE_LOAD_FAULT)?;
            let low = read(cpu, address).ok_or(CAUSE_LOAD_DESCRIPTOR)?;
            let high = read(cpu, address.wrapping_add(4)).ok_or(CAUSE_LOAD_DESCRIPTOR)?;
            Ok(Descriptor {
                cache: descriptor_cache(low, high, generation),
                access_address: None,
            })
        },
        |_, _, _| CAUSE_LOAD_FAULT,
    );
    let cache = match loaded {
        Ok(ProtectedLoad::Null) => legacy::SegmentCache {
            unusable: 1,
            ..Default::default()
        },
        Ok(ProtectedLoad::Descriptor(d)) if d.cache.attributes & 1 != 0 => d.cache,
        Ok(ProtectedLoad::Descriptor(_)) => {
            set_cause(CAUSE_LOAD_ACCESSED);
            return false;
        }
        Err(cause) => {
            set_cause(cause);
            return false;
        }
    };
    if flat
        && matches!(segment, SegmentId::Ds | SegmentId::Es)
        && !legacy::flat32_cache(&cache, segment as usize, cpu.legacy.cpl)
    {
        set_cause(CAUSE_LOAD_FLAT);
        return false;
    }
    observe(cpu, segment, &cache);
    install(cpu, segment, value, cache);
    true
}

/// The rest of an ordinary block from its instruction at op index `from`, with
/// `limit` steps (decision-29 §4, `RET_MACHINE_DEFER`). The same walk the block
/// takes interpreted, entered at an instruction boundary.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_suffix<const ROUTED: bool, const ORDER: u8>(
    ir: &IrBlock,
    cpu: &mut CpuState,
    memory: &Memory,
    scratch: &mut impl ScratchBuffer,
    limit: u64,
    exit_word: &std::sync::atomic::AtomicU64,
    task_switch: &mut tasks::SwitchState,
    from: usize,
) -> Progress {
    execute_instructions_from::<ROUTED, ORDER, false>(
        ir,
        cpu,
        memory,
        scratch,
        limit,
        exit_word,
        task_switch,
        from,
    )
}

/// The op index of instruction `ordinal` (its `InsnStart`).
pub(crate) fn instruction_op(ir: &IrBlock, ordinal: u64) -> usize {
    ir.ops
        .iter()
        .enumerate()
        .filter(|(_, op)| matches!(op, IrOp::InsnStart { .. }))
        .nth(ordinal as usize)
        .map(|(at, _)| at)
        .expect("a deferred ordinal inside its block")
}

/// The walk result of `count` completed lowered instructions: the default
/// outcome of the last, as `execute_instructions` reports it.
pub(crate) fn completed(count: u64) -> Progress {
    Progress {
        sti_shadow: false,
        ss_shadow: 0,
        steps: count,
        retired: count,
        outcome: Some(Ok(Outcome {
            retired: true,
            ..Outcome::default()
        })),
    }
}

/// The walk result of a CLI/STI or POPF singleton a compiled block completed
/// with `RET_MACHINE_BOUNDARY` (xj-to9.79): `execute_checked`'s for it, an
/// outcome that arms the STI shadow or reports a context change.
pub(crate) fn completed_at_boundary(count: u64, arm_sti: bool, context_changed: bool) -> Progress {
    Progress {
        sti_shadow: false,
        ss_shadow: 0,
        steps: count,
        retired: count,
        outcome: Some(Ok(Outcome {
            retired: true,
            arm_sti,
            context_changed,
            ..Outcome::default()
        })),
    }
}

/// Keep SS outcome construction off flag and data-load completion paths.
#[cold]
#[inline(never)]
pub(crate) fn completed_ss_at_boundary(count: u64, context_changed: bool) -> Progress {
    let mut progress = completed_at_boundary(count, false, context_changed);
    progress.outcome.as_mut().unwrap().as_mut().unwrap().arm_ss =
        crate::vm::SS_HOLD | crate::vm::NMI_HOLD;
    progress
}

/// The walk result of `steps` interpreted turns of one string instruction
/// (xj-to9.76): one element each, the last retiring it when `retired`
/// (`L::String` leaves `Outcome::retired` clear while iterations remain).
pub(crate) fn string_progress(steps: u64, retired: bool) -> Progress {
    Progress {
        sti_shadow: false,
        ss_shadow: 0,
        steps,
        retired: u64::from(retired),
        outcome: Some(Ok(Outcome {
            retired,
            ..Outcome::default()
        })),
    }
}

/// Whether a walk result is `count` completed instructions with the default
/// outcome: what a compiled prefix of that length reports.
pub(crate) fn is_completed(progress: &Progress, count: u64) -> bool {
    progress.steps == count
        && progress.retired == count
        && !progress.sti_shadow
        && progress.ss_shadow == 0
        && progress.outcome.as_ref().is_none_or(|outcome| {
            outcome
                .as_ref()
                .is_ok_and(|outcome| outcome.retired && plain_outcome(outcome))
        })
}

/// How a deferred suffix ended, for the exit-reason census.
pub(crate) fn suffix_kind(progress: &Progress) -> usize {
    match &progress.outcome {
        Some(Ok(outcome)) if outcome.exit.is_some() => 1,
        Some(Ok(_)) | None => 0,
        Some(Err(Exit::MmioRead { .. } | Exit::MmioWrite { .. })) => 2,
        Some(Err(Exit::Exception { .. })) => 3,
        Some(Err(_)) => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{FlagMask, MemOrder, MemoryAccess, Val};

    #[test]
    fn completion_accepts_a_plain_outcome_with_exact_counts() {
        let mut progress = completed(3);
        progress.outcome = None;
        assert!(is_completed(&progress, 3));
        assert!(!is_completed(&progress, 2));
        progress.retired = 2;
        assert!(!is_completed(&progress, 3));
        progress = completed_at_boundary(3, false, true);
        assert!(!is_completed(&progress, 3));
    }

    fn store() -> IrOp {
        IrOp::Store {
            fault: MemoryAccess::new(4, false, false),
            addr: Val::Temp(0),
            src: Val::Temp(1),
            size: 4,
            order: MemOrder::None,
        }
    }

    fn load() -> IrOp {
        IrOp::Load {
            fault: MemoryAccess::new(4, false, false),
            dst: 1,
            addr: Val::Temp(0),
            size: 4,
        }
    }

    fn add(set_flags: FlagMask) -> IrOp {
        IrOp::Add {
            dst: 2,
            a: Val::Temp(1),
            b: Val::Imm(1),
            size: 4,
            set_flags,
        }
    }

    fn write_eax() -> IrOp {
        IrOp::WriteReg {
            reg: crate::Reg::Rax,
            src: Val::Temp(2),
            size: 4,
        }
    }

    /// Decision-30 §3, the compiled-fallibility rule, on the shapes it
    /// refuses: a register or flag commit before an access, a second store.
    /// The lockstep's commit-before-fault programs (POP to MMIO and ROM,
    /// LEAVE from MMIO, RCL and ADC on ROM) lift without these shapes: the
    /// lifter defers flag writes past an instruction's store and writes ESP
    /// last. The rule keeps a lift that has one exact.
    #[test]
    fn a_commit_before_an_op_that_can_defer_stays_interpreted() {
        assert!(lowered_instruction(&[
            load(),
            add(FlagMask::NONE),
            store(),
            write_eax()
        ]));
        assert!(lowered_instruction(&[
            IrOp::Legacy(L::Checkpoint),
            load(),
            add(FlagMask::NONE),
            store(),
            write_eax(),
        ]));
        assert!(!lowered_instruction(&[write_eax(), store()]));
        assert!(!lowered_instruction(&[write_eax(), load()]));
        assert!(!lowered_instruction(&[load(), add(FlagMask::ALL), store()]));
        assert!(!lowered_instruction(&[store(), load()]));
        assert!(!lowered_instruction(&[store(), store()]));
        assert!(!lowered_instruction(&[
            IrOp::SetCf { value: Some(true) },
            IrOp::Legacy(L::Flat32Address {
                dst: 0,
                segment: crate::legacy::SegmentId::Ds,
                offset: Val::Imm(0),
                bytes: 4,
                access: crate::AccessKind::Read,
            }),
        ]));
    }

    #[test]
    fn leave_is_fallible_and_commits_after_its_read() {
        let leave = || IrOp::Legacy(L::Leave { size: 2 });
        assert!(lowered_instruction(&[leave()]));
        assert!(lowered_segmented_instruction(&[leave()]));
        assert!(!lowered_instruction(&[write_eax(), leave()]));
        assert!(!lowered_instruction(&[leave(), load()]));
        assert!(!lowered_instruction(&[IrOp::Legacy(L::Leave { size: 8 })]));
    }

    /// Decision-34 §3 (J5a): a Segmented operand check is an op that can
    /// defer and commits nothing, under the same rule: it may precede the
    /// access it forms, never follow a commit.
    #[test]
    fn a_segmented_operand_check_is_fallible_and_commits_nothing() {
        let check = || {
            IrOp::Legacy(L::SegmentedAddress {
                dst: 0,
                segment: crate::legacy::SegmentId::Ss,
                offset: Val::Imm(0),
                bytes: 4,
                access: crate::AccessKind::Read,
                proof: crate::legacy::SegmentAccessProof::new(
                    crate::legacy::SegmentCache::default(),
                    crate::AccessKind::Read,
                ),
            })
        };
        assert!(lowered_segmented_instruction(&[
            check(),
            load(),
            add(FlagMask::NONE),
            write_eax()
        ]));
        assert!(!lowered_segmented_instruction(&[write_eax(), check()]));
        assert!(!lowered_segmented_instruction(&[
            IrOp::SetCf { value: Some(true) },
            check()
        ]));
        // Flat32's lowering never meets one.
        assert!(!lowered_instruction(&[check(), load()]));
    }
}
