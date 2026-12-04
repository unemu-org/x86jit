//! The Machine lowering of the shared translator (decision-29, J1).
//!
//! A compiled Machine block completes a prefix of its block and returns where
//! the next instruction starts: `RET_CONTINUE` after the whole block,
//! `RET_MACHINE_DEFER` before an instruction it does not complete (nothing of
//! which is committed), `RET_MACHINE_STOP` after a store that left the
//! dispatch word set. The completed count goes to `MemCtx::machine_ordinal`,
//! baked at the exit site; the dispatcher charges it. Loads and stores call
//! the `jit_abi::machine` helpers, which run the interpreter's checked access.
//!
//! Decision-31 (J2b): every static exit chains. A JMP, Jcc, LOOP-family,
//! direct CALL or fall-through exit loads its link slot and returns
//! `RET_CHAIN` (filled) or `RET_LINK` (empty); a near CALL pushes the shadow
//! return ring and a near RET predicts through it (`RET_RETURN_MISS` on a
//! miss). Each of them means that the whole block completed and RIP holds
//! the successor. Indirect exits return `RET_CONTINUE`.
use super::*;
use x86jit_core::jit_abi::machine as abi;
use x86jit_core::jit_abi::MEMCTX_GUEST_BASE;
use x86jit_core::jit_abi::{MemCtx, RET_MACHINE_BOUNDARY, RET_MACHINE_DEFER, RET_MACHINE_STOP};
use x86jit_core::legacy::LegacyOp;

const RBP: usize = 5;

/// `Flags::if_` in `CpuState`.
const IF_FLAG: i32 = (std::mem::offset_of!(x86jit_core::CpuState, flags)
    + std::mem::offset_of!(x86jit_core::Flags, if_)) as i32;

pub(crate) struct MachineLowering {
    config: u64,
    a20_enabled: bool,
    context: x86jit_core::MachineContext,
    plain_segment_load: bool,
    /// The ordinal of the instruction being translated.
    ordinal: u64,
    started: bool,
    /// Set by a store whose helper reported `ACCESS_STOP`.
    stop: Variable,
    /// A store has been translated, so instruction starts test `stop`.
    stored: bool,
    /// The block's last transfer (decision-31 §3).
    exit: abi::MachineExit,
    /// The view's read and write tag offsets for the unit's CPL
    /// (decision-32 §3): its key names the CPL, so the U/S check is free.
    tags: (i32, i32),
    /// A real-mode Direct block (decision-34 §3, J5d): its instructions are
    /// classified by `lowered_direct_instruction`.
    direct: bool,
    /// A Checked block (decision-34 §3, J5c/J5e): its instructions are
    /// classified by `lowered_checked_instruction`, its `Address` checks are
    /// the live rule of its regime, and a taken Jcc or checked LOOP target
    /// is checked against the live CS cache.
    checked: bool,
    /// A Checked block of the V86 regime (`virtual8086_access`).
    v86: bool,
    single: bool,
    /// A protected-mode Segmented block (decision-34 §3, J5a): its
    /// instructions are classified by `lowered_segmented_instruction`, its
    /// data and stack operands are checked against the live cache
    /// (`machine_segmented_address`), its CS operands against the baked CS
    /// proof, and a taken Jcc or checked LOOP target against the live CS
    /// limit.
    segmented: bool,
    /// A Direct block on the Shared walk (its lift ends in the walk marker);
    /// the ordinary Direct walk otherwise (J5b).
    shared: bool,
    /// A Flat32 block, whose DS and ES loads must stay flat (J5b).
    flat: bool,
    /// A load requiring context reselection has been lowered (decision-34
    /// §§5, 7). Canonical MOV/POP paragraph loads preserve the ordinary edge.
    loaded: bool,
    /// Clock: none; compilation-local SSA outcome bits, never cached guest state.
    ss_boundary: Option<Value>,
    stack_bytes: u8,
    paged: bool,
}

impl MachineLowering {
    pub(crate) fn new(builder: &mut FunctionBuilder, config: u64, ir: &IrBlock) -> Self {
        let stop = builder.declare_var(types::I8);
        let clear = builder.ins().iconst(types::I8, 0);
        builder.def_var(stop, clear);
        let first_end = ir
            .ops
            .iter()
            .skip(1)
            .position(|op| matches!(op, IrOp::InsnStart { .. }))
            .map_or(ir.ops.len(), |at| at + 1);
        Self {
            config: config & !abi::CONFIG_A20_ENABLED,
            a20_enabled: config & abi::CONFIG_A20_ENABLED != 0,
            context: ir.legacy_context.unwrap(),
            plain_segment_load: abi::plain_segment_load(&ir.ops[..first_end]),
            ordinal: 0,
            started: false,
            stop,
            stored: false,
            exit: abi::machine_exit(ir),
            tags: abi::tag_offsets(ir.legacy_context.map_or(0, |c| c.cpl)),
            direct: abi::direct_block(ir),
            checked: abi::checked_block(ir),
            v86: ir
                .legacy_context
                .is_some_and(|c| c.regime == x86jit_core::legacy::MachineRegime::Virtual8086),
            single: ir.icount == 1,
            segmented: abi::segmented_block(ir),
            shared: abi::shared_walk(ir),
            flat: ir
                .legacy_context
                .is_some_and(|c| c.segment_class == x86jit_core::SegmentClass::Flat32),
            loaded: false,
            ss_boundary: None,
            stack_bytes: ir.legacy_context.unwrap().stack_address_bits / 8,
            paged: ir.legacy_context.is_some_and(|c| c.paging_enabled),
        }
    }
}

/// Translate one ordinary Machine block (decision-29 §4).
#[allow(clippy::too_many_arguments)]
pub fn translate_machine_block(
    builder: &mut FunctionBuilder,
    ir: &IrBlock,
    offsets: &CpuOffsets,
    alloc_slot: &mut dyn FnMut() -> u64,
    helpers: Helpers,
    consistency: MemConsistency,
    access_config: u64,
) -> Box<[u64]> {
    super::translate_block_for_target(
        builder,
        ir,
        offsets,
        alloc_slot,
        helpers,
        consistency,
        None,
        0,
        false,
        cfg!(target_arch = "aarch64"),
        Some(access_config),
    )
}

impl Translator<'_, '_> {
    /// At op `index`: an instruction start tests a pending STOP, then defers an
    /// instruction the lowering does not complete. Returns whether the block
    /// ends here.
    pub(super) fn machine_instruction(&mut self, ops: &[IrOp], index: usize) -> bool {
        let IrOp::InsnStart { guest_addr } = ops[index] else {
            return false;
        };
        let machine = self.machine.as_mut().unwrap();
        let ordinal = if machine.started {
            machine.ordinal + 1
        } else {
            0
        };
        machine.started = true;
        machine.ordinal = ordinal;
        if machine.stored {
            let stop = self.builder.use_var(machine.stop);
            let stopped = self.builder.create_block();
            let next = self.builder.create_block();
            self.builder.set_cold_block(stopped);
            self.builder.ins().brif(stop, stopped, &[], next, &[]);
            self.builder.seal_block(stopped);
            self.builder.seal_block(next);
            self.builder.switch_to_block(stopped);
            self.machine_exit(RET_MACHINE_STOP, guest_addr, ordinal);
            self.builder.switch_to_block(next);
        }
        let body = &ops[index + 1..];
        let end = body
            .iter()
            .position(|op| matches!(op, IrOp::InsnStart { .. }))
            .unwrap_or(body.len());
        self.machine.as_mut().unwrap().plain_segment_load = abi::plain_segment_load(&body[..end]);
        let machine = self.machine.as_ref().unwrap();
        let lowered = if machine.direct {
            abi::lowered_direct_instruction(&body[..end], machine.shared)
                || machine.single
                    && abi::lowered_instruction(&body[..end - usize::from(machine.shared)])
        } else if machine.checked {
            abi::lowered_checked_instruction(&body[..end], machine.v86)
                || machine.v86 && machine.single && abi::lowered_instruction(&body[..end])
        } else if machine.segmented {
            abi::lowered_segmented_instruction(&body[..end])
                || machine.single && abi::lowered_instruction(&body[..end])
                || body[..end]
                    .last()
                    .is_some_and(|op| abi::string_meta(op).is_some())
                    && abi::lowered_instruction(&body[..end])
        } else {
            abi::lowered_instruction(&body[..end])
        };
        if lowered || machine.single && abi::ss_load_instruction(&body[..end], machine.context) {
            return false;
        }
        self.emit_insn_start(&guest_addr);
        self.machine_exit(RET_MACHINE_DEFER, guest_addr, ordinal);
        true
    }

    fn machine_exit(&mut self, code: u64, rip: u64, ordinal: u64) {
        let rip = self.iconst(rip);
        self.store_cpu(self.offsets.rip, rip);
        let ordinal = self.iconst(ordinal);
        self.store_mem(
            std::mem::offset_of!(MemCtx, machine_ordinal) as i32,
            ordinal,
        );
        self.ret(code);
    }

    /// A run-time defer of the current instruction, in a cold block that ends.
    fn machine_defer_if(&mut self, deferred: Value) {
        let ok = self.begin_trap_fork(deferred);
        let cold = self.builder.current_block().unwrap();
        self.builder.set_cold_block(cold);
        let ordinal = self.machine.as_ref().unwrap().ordinal | abi::HELPER_DEFER;
        self.machine_exit(RET_MACHINE_DEFER, self.cur_addr, ordinal);
        self.builder.switch_to_block(ok);
    }

    /// The Machine lowering of an op, or `None` for the shared lowering.
    pub(super) fn machine_op(&mut self, op: &IrOp) -> Option<bool> {
        let config = self.machine.as_ref().unwrap().config;
        match op {
            IrOp::Load {
                dst, addr, size, ..
            } => {
                let addr = self.val(*addr);
                let value = if config & abi::CONFIG_ROUTED == 0 {
                    self.machine_inline_load(addr, *size, config)
                } else {
                    self.machine_helper_load(addr, *size, config)
                };
                self.set(*dst, value);
                Some(false)
            }
            IrOp::Store {
                addr, src, size, ..
            } => {
                let addr = self.val(*addr);
                let value = self.val(*src);
                let stopped = if config & abi::CONFIG_ROUTED == 0 {
                    self.machine_inline_store(addr, value, *size, config)
                } else {
                    self.machine_helper_store(addr, value, *size, config)
                };
                let machine = self.machine.as_mut().unwrap();
                machine.stored = true;
                let stop = machine.stop;
                let before = self.builder.use_var(stop);
                let after = self.builder.ins().bor(before, stopped);
                self.builder.def_var(stop, after);
                Some(false)
            }
            // The whole-operand check at the end of the 32-bit linear space
            // (`interp::legacy::flat32_address`); the fault is the interpreter's.
            IrOp::Legacy(LegacyOp::Flat32Address {
                dst, offset, bytes, ..
            }) => {
                let offset = self.val(*offset);
                let last = u64::from(u32::MAX) - u64::from(bytes.saturating_sub(1));
                let deferred =
                    self.builder
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedGreaterThan, offset, last as i64);
                self.machine_defer_if(deferred);
                self.set(*dst, offset);
                Some(false)
            }
            // The 486 alignment gate (decision-32 §6), emitted at CPL 3 with
            // CR0.AM set: #AC needs CPL 3, CR0.AM and EFLAGS.AC (SDM Vol 3A
            // §7.15, Event 17, p. 7-53), so with both set the instruction
            // defers before any effect and the interpreter decides it. AC
            // changes only through deferred instructions (POPF), but both
            // bits are read live. There is no CPL test: the lifter emits the
            // gate only at CPL 3 (`lift::legacy::lower`), and the unit's key
            // names its CPL, so it never runs at another.
            IrOp::Legacy(LegacyOp::I486Gate) => {
                self.machine_alignment_gate();
                Some(false)
            }
            // Decision-34 §3 (J5c/J5e): every operand check of a Checked
            // block, the interpreter's function of its regime
            // (`machine_real_address`, `machine_v86_address`).
            IrOp::Legacy(LegacyOp::Address {
                dst,
                segment,
                offset,
                bytes,
                ..
            }) if self.machine.as_ref().unwrap().checked => {
                let offset = self.val(*offset);
                let linear = if self.machine.as_ref().unwrap().v86 {
                    self.machine_v86_address(*segment, offset, *bytes)
                } else {
                    self.machine_real_address(*segment, offset, *bytes)
                };
                self.set(*dst, linear);
                Some(false)
            }
            // Decision-34 §3 (J5a): an operand of a protected-mode Segmented
            // block. CS is baked from the lift's proof, which the unit's key
            // names; every other segment, whose proof the lift baked too in
            // an unpaged block, is checked against its live cache, so one
            // unit serves every data segment its code runs under (Q1).
            IrOp::Legacy(LegacyOp::SegmentedAddress {
                dst,
                segment,
                offset,
                bytes,
                access,
                proof,
            }) if self.machine.as_ref().unwrap().segmented => {
                let offset = self.val(*offset);
                let linear = if *segment == x86jit_core::legacy::SegmentId::Cs {
                    self.machine_baked_address(abi::segment_proof(proof), offset, *bytes)
                } else {
                    self.machine_segmented_address(*segment, offset, *bytes, *access)
                };
                self.set(*dst, linear);
                Some(false)
            }
            IrOp::Legacy(LegacyOp::Address {
                dst,
                segment,
                offset,
                bytes,
                access,
            }) if self.machine.as_ref().unwrap().segmented => {
                let offset = self.val(*offset);
                let linear = self.machine_segmented_address(*segment, offset, *bytes, *access);
                self.set(*dst, linear);
                Some(false)
            }
            // The live segment check of a Flat32 FS or GS operand (decision-32
            // §6): the passing subset of the interpreter's `legacy::access`
            // (SDM Vol 3A §§3.4.5.1, 6.3-6.4; 80386 PRM §§6.3.1.1-6.3.1.2
            // pp. 6-4-6). A usable expand-up data segment, writable for a
            // store, whose limit holds the whole operand, gives base + offset
            // mod 2^32; anything else defers, and the interpreter raises the
            // #GP or #SS. An operand that wraps past 4 GiB crosses a page and
            // defers at its access.
            IrOp::Legacy(LegacyOp::Address {
                dst,
                segment,
                offset,
                bytes,
                access,
            }) => {
                use x86jit_core::legacy::{LegacyCpuState, SegmentCache};
                use x86jit_core::CpuState;
                let cache = (std::mem::offset_of!(CpuState, legacy)
                    + std::mem::offset_of!(LegacyCpuState, segments)
                    + *segment as usize * std::mem::size_of::<SegmentCache>())
                    as i32;
                let field = |f: usize| cache + f as i32;
                let offset = self.val(*offset);
                let base = self.builder.ins().uload32(
                    MemFlagsData::trusted(),
                    self.cpu,
                    field(std::mem::offset_of!(SegmentCache, base)),
                );
                let limit = self.builder.ins().uload32(
                    MemFlagsData::trusted(),
                    self.cpu,
                    field(std::mem::offset_of!(SegmentCache, limit)),
                );
                let attributes = self.builder.ins().uload16(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.cpu,
                    field(std::mem::offset_of!(SegmentCache, attributes)),
                );
                let unusable = self.builder.ins().uload8(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.cpu,
                    field(std::mem::offset_of!(SegmentCache, unusable)),
                );
                // Type bits 3:1: code, expand-down, writable.
                let (mask, want) = if *access == x86jit_core::AccessKind::Write {
                    (0xe, 0x2)
                } else {
                    (0xc, 0)
                };
                let kind = self.builder.ins().band_imm_s(attributes, mask);
                let wrong = self.builder.ins().icmp_imm_s(IntCC::NotEqual, kind, want);
                let unusable = self.builder.ins().icmp_imm_s(IntCC::NotEqual, unusable, 0);
                let last = self
                    .builder
                    .ins()
                    .iadd_imm_s(offset, i64::from(bytes.saturating_sub(1)));
                let beyond = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, last, limit);
                let refused = self.builder.ins().bor(wrong, unusable);
                let refused = self.builder.ins().bor(refused, beyond);
                self.machine_defer_if(refused);
                let linear = self.builder.ins().iadd(base, offset);
                let linear = self.builder.ins().band_imm_s(linear, 0xffff_ffff);
                self.set(*dst, linear);
                Some(false)
            }
            // Decision-34 §5 (J5b): a DS, ES, FS or GS load. In real mode
            // (a Direct block, or a big-real Checked one) inline as
            // `reload_real` loads it on the 80386: the selector, base =
            // selector << 4 and the cache usable, the limit and attributes
            // kept (SDM Vol 3B §23.1.1; decision-18 §1). In V86 inline as
            // `reload_virtual8086`: base = selector << 4, limit FFFFh, a
            // writable data segment (SDM Vol 3B §23.2 p. 23-5; 80386 PRM
            // §15.1.2 pp. 15-2-3). In protected mode through the load
            // helper, which defers having written nothing when it cannot
            // complete the load without an effect (`machine_segment`).
            // Later operands read the new cache live.
            IrOp::Legacy(LegacyOp::LoadSegment {
                segment,
                value,
                inhibit,
            }) => {
                use x86jit_core::legacy::SegmentCache;
                let before_ss =
                    (*segment == x86jit_core::SegmentId::Ss).then(|| self.machine_ss_image());
                let selector = self.val(*value);
                let selector = self.builder.ins().band_imm_s(selector, 0xffff);
                let machine = self.machine.as_ref().unwrap();
                let (real, v86) = (
                    machine.direct || (machine.checked && !machine.v86),
                    machine.checked && machine.v86,
                );
                if real || v86 {
                    self.machine_store_selector(*segment, selector);
                    let field = |f: usize| Self::machine_cache_field(*segment, f);
                    let base = self.builder.ins().ishl_imm_s(selector, 4);
                    self.builder.ins().istore32(
                        MemFlagsData::trusted(),
                        base,
                        self.cpu,
                        field(std::mem::offset_of!(SegmentCache, base)),
                    );
                    if v86 {
                        let limit = self.iconst(0xffff);
                        self.builder.ins().istore32(
                            MemFlagsData::trusted(),
                            limit,
                            self.cpu,
                            field(std::mem::offset_of!(SegmentCache, limit)),
                        );
                        // Attributes 93h; the unusable marker and the
                        // reserved byte zero.
                        let tag = self.iconst(0x93);
                        self.builder.ins().istore32(
                            MemFlagsData::trusted(),
                            tag,
                            self.cpu,
                            field(std::mem::offset_of!(SegmentCache, attributes)),
                        );
                    } else {
                        let clear = self.iconst(0);
                        self.builder.ins().istore8(
                            MemFlagsData::trusted(),
                            clear,
                            self.cpu,
                            field(std::mem::offset_of!(SegmentCache, unusable)),
                        );
                    }
                } else {
                    let meta = *segment as u64 | if machine.flat { abi::SEGMENT_FLAT } else { 0 };
                    let paged = machine.paged;
                    let meta = self.iconst(meta);
                    let config = self.iconst(config);
                    let helper = if *segment == x86jit_core::SegmentId::Ss {
                        self.helpers.machine_stack_segment
                    } else if paged {
                        self.helpers.machine_segment_paged
                    } else {
                        self.helpers.machine_segment
                    };
                    let call =
                        self.call_helper(helper, &[self.cpu, self.mem, meta, selector, config]);
                    let status = self.builder.inst_results(call)[0];
                    let deferred = self.builder.ins().icmp_imm_s(
                        IntCC::NotEqual,
                        status,
                        abi::ACCESS_DONE as i64,
                    );
                    self.machine_defer_if(deferred);
                }
                if let Some(before) = before_ss {
                    let after = self.machine_ss_image();
                    let mut unchanged = self.builder.ins().icmp(IntCC::Equal, before[0], after[0]);
                    for i in 1..3 {
                        let same = self.builder.ins().icmp(IntCC::Equal, before[i], after[i]);
                        unchanged = self.builder.ins().band(unchanged, same);
                    }
                    let arm = if *inhibit { abi::BOUNDARY_ARM_SS } else { 0 };
                    let stable = self.iconst(arm);
                    let changed = self.iconst(arm | abi::BOUNDARY_CONTEXT);
                    let bits = self.builder.ins().select(unchanged, stable, changed);
                    self.machine.as_mut().unwrap().ss_boundary = Some(bits);
                }
                let machine = self.machine.as_mut().unwrap();
                // The block's class is tested at the load: Checked real
                // caches may retain limits/attributes (SDM Vol 3B §23.1.1),
                // whereas Direct and paged V86 keep canonical paragraphs
                // (SDM Vol 3B §23.2; decision-34 §7).
                // With A20 off, a selector reload can invalidate the raw
                // Shared walk, including a chained unit's deferred suffix.
                // The keyed gate is snapshotted for both compilation paths.
                if *segment == x86jit_core::SegmentId::Ss
                    || !abi::stable_load_context(machine.context)
                    || !machine.plain_segment_load
                    || (machine.direct && !machine.a20_enabled)
                {
                    machine.loaded = true;
                }
                Some(false)
            }
            // A live instruction field (decision-30 §5): one load of its bytes
            // from the bus address the fetch translated, where the op stands.
            IrOp::Legacy(LegacyOp::LiveField {
                dst,
                bus,
                bytes,
                extend,
            }) => {
                let base = self.load_mem(MEMCTX_BASE);
                let guest_base = self.load_mem(MEMCTX_GUEST_BASE);
                let at = self.builder.ins().iadd_imm_s(base, *bus as i64);
                let host = self.builder.ins().isub(at, guest_base);
                let ty = int_ty(*bytes);
                let raw = self
                    .builder
                    .ins()
                    .load(ty, MemFlagsData::trusted(), host, 0);
                let value = if *extend == 0 {
                    self.builder.ins().uextend(types::I64, raw)
                } else {
                    let signed = self.builder.ins().sextend(types::I64, raw);
                    if *extend >= 64 {
                        signed
                    } else {
                        self.builder
                            .ins()
                            .band_imm_s(signed, ((1u64 << *extend) - 1) as i64)
                    }
                };
                self.set(*dst, value);
                Some(false)
            }
            // MOV r/m, Sreg: the selector, read live (decision-30 §3).
            IrOp::Legacy(LegacyOp::ReadSelector { dst, segment }) => {
                use x86jit_core::legacy::SegmentId;
                let index = match segment {
                    SegmentId::Es => 0,
                    SegmentId::Cs => 1,
                    SegmentId::Ss => 2,
                    SegmentId::Ds => 3,
                    SegmentId::Fs => 4,
                    SegmentId::Gs => 5,
                };
                self.machine_selector(*dst, index);
                Some(false)
            }
            IrOp::ReadSelector { dst, segment } => {
                self.machine_selector(*dst, *segment);
                Some(false)
            }
            IrOp::ReadReg { dst, reg } if reg.gpr_index().is_none() => {
                let index = match reg {
                    Reg::Es => 0,
                    Reg::Cs => 1,
                    Reg::Ss => 2,
                    Reg::Ds => 3,
                    _ => unreachable!("a lowered register read: {reg:?}"),
                };
                self.machine_selector(*dst, index);
                Some(false)
            }
            // A checkpoint saves the interpreter's rollback image. The
            // classifier admits an instruction holding one only when nothing
            // that can defer follows its first commit (decision-30 §3).
            IrOp::Legacy(LegacyOp::Checkpoint) => Some(false),
            // A stack header (xj-to9.96) is the interpreter's: the ops of
            // its sequence follow it and are lowered one by one.
            IrOp::Legacy(LegacyOp::FusedPush32 { .. } | LegacyOp::FusedPop32 { .. }) => Some(false),
            // DIV and IDIV: the shared helper; #DE defers, and the
            // interpreter raises it (decision-30 §3).
            IrOp::Div {
                quot,
                rem,
                hi,
                lo,
                divisor,
                size,
                signed,
            } => {
                let (hi, lo, divisor) = (self.val(*hi), self.val(*lo), self.val(*divisor));
                let width = self.iconst(u64::from(*size));
                let signed = self.iconst(u64::from(*signed));
                let (slot, call) =
                    self.call_with_out_slot(self.helpers.div, &[hi, lo, divisor, width, signed]);
                let fault = self.builder.inst_results(call)[0];
                self.machine_defer_if(fault);
                let q = self
                    .builder
                    .ins()
                    .stack_load(types::I64, types::I64, slot, 0);
                let r = self
                    .builder
                    .ins()
                    .stack_load(types::I64, types::I64, slot, 8);
                self.set(*quot, q);
                self.set(*rem, r);
                Some(false)
            }
            IrOp::Legacy(LegacyOp::Transfer {
                cs: Some(cs),
                ip,
                size,
                return_ip: Some(return_ip),
            }) => {
                let meta = u64::from(*size) | (u64::from(*return_ip) << 32);
                self.machine_far(meta, Some(*ip), Some(*cs));
                Some(true)
            }
            IrOp::Legacy(LegacyOp::Return {
                size,
                far: true,
                pop_extra,
            }) => {
                let meta = u64::from(*size) | (1 << 8) | (u64::from(*pop_extra) << 16);
                self.machine_far(meta, None, None);
                Some(true)
            }
            // LOOP, LOOPE, LOOPNE, JECXZ: the count and the branch, as the
            // interpreter's `execute_loop`. The target cannot fault: CS's
            // limit is 0xFFFFFFFF (SDM Vol 2A LOOP/LOOPcc p. 3-571).
            IrOp::Legacy(LegacyOp::Loop {
                kind,
                count_bits,
                check_target,
                taken,
                next,
            }) => {
                // J5e: a Checked block checks a taken target against the
                // live CS cache (`interp::legacy::loop_ip`); J5a: so does a
                // Segmented block.
                let machine = self.machine.as_ref().unwrap();
                let check = *check_target && (machine.checked || machine.segmented);
                self.machine_loop(
                    *kind,
                    *count_bits / 8,
                    u64::from(*taken),
                    u64::from(*next),
                    check,
                );
                Some(true)
            }
            // The compact real-mode LOOP, LOOPE, LOOPNE and JCXZ of a Direct
            // block (`lift::legacy`): CX counts, and the lift proved the
            // target inside the FFFFh CS limit, so it cannot fault (80386 PRM
            // §17 LOOP/LOOPcc; the interpreter's `exec_loop_cx`).
            IrOp::LoopCx {
                kind,
                taken,
                fallthrough,
            } => {
                self.machine_loop(*kind, 2, *taken & 0xffff, *fallthrough, false);
                Some(true)
            }
            // Decision-34 §3 (J5d): the Direct data gate, the model-constant
            // FFFFh limit of a real-mode operand (`interp::legacy`'s Direct
            // `segment_access` arm; 80386 PRM §14.1 p. 14-1, §14.6 Table
            // 14-1). The whole operand must end at or below FFFFh; otherwise
            // the instruction defers and the interpreter raises #GP or #SS.
            IrOp::SegLimitCheck { offset, size, .. } => {
                let offset = self.val(*offset);
                self.machine_direct_gate(offset, *size);
                Some(false)
            }
            // The real-mode SS:SP operand (`interp::legacy::
            // direct_stack_address`): the whole-operand gate, then the
            // selector-derived linear address, SS read live (80386 PRM
            // §17.1.3: SS.B = 0 selects SP).
            IrOp::Legacy(LegacyOp::DirectStackAddress {
                dst, offset, bytes, ..
            }) => {
                let offset = self.val(*offset);
                self.machine_direct_gate(offset, *bytes);
                let ss = self.builder.ins().uload16(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.cpu,
                    std::mem::offset_of!(x86jit_core::CpuState, ss) as i32,
                );
                let base = self.builder.ins().ishl_imm_s(ss, 4);
                let linear = self.builder.ins().iadd(base, offset);
                self.set(*dst, linear);
                Some(false)
            }
            // The fused stack headers stand for the ops that follow them,
            // which this lowering translates; the walk marker is the
            // interpreter's.
            IrOp::Legacy(
                LegacyOp::FusedPush { .. } | LegacyOp::FusedPop { .. } | LegacyOp::SharedWalk,
            ) => Some(false),
            // A near transfer in a Flat32 context: the 32-bit target, whose CS
            // limit check cannot fail (`interp::legacy::target`). It ends the
            // block. A direct target chains (decision-31 §3); a near CALL
            // pushes the return ring first, a near RET predicts through it,
            // and any other indirect target returns to the dispatcher's turn.
            IrOp::Jump { target: operand } => {
                let target = self.val(*operand);
                let target = self.builder.ins().band_imm_s(target, 0xffff_ffff);
                self.store_cpu(self.offsets.rip, target);
                let exit = self.machine.as_ref().unwrap().exit;
                if let abi::MachineExit::Call(return_addr) = exit {
                    let cont_slot = (self.alloc_slot)();
                    self.emit_ret_push(return_addr, cont_slot);
                }
                match (operand, exit) {
                    (Val::Imm(_), _) => self.machine_chain(),
                    (_, _) if self.machine.as_ref().unwrap().loaded => self.machine_context_exit(),
                    (_, abi::MachineExit::Return) => self.emit_ret_predict(target),
                    _ => self.ret(RET_CONTINUE),
                }
                Some(true)
            }
            IrOp::Branch {
                cond,
                taken,
                fallthrough,
                ..
            } => {
                let (c, inverted) = self.eval_cond_polarity(*cond);
                let tk = self.builder.create_block();
                let fl = self.builder.create_block();
                let (then, other) = if inverted { (fl, tk) } else { (tk, fl) };
                self.builder.ins().brif(c, then, &[], other, &[]);
                self.builder.seal_block(tk);
                self.builder.seal_block(fl);
                self.builder.switch_to_block(tk);
                // J5e: a taken target of a Checked block is checked against
                // the live CS cache, as the interpreter's `target` checks it
                // (SDM Vol 2A Jcc, "Operation"); the fallthrough is the next
                // fetch's. J5a: so is a Segmented block's, whose CS is a code
                // segment (`legacy::derive_context`), so the execute right
                // holds and the unusable marker and the limit decide.
                let machine = self.machine.as_ref().unwrap();
                if machine.checked || machine.segmented {
                    let refused = self.machine_code_target(*taken & 0xffff_ffff);
                    self.machine_defer_if(refused);
                }
                let target = self.iconst(*taken & 0xffff_ffff);
                self.store_cpu(self.offsets.rip, target);
                self.machine_chain();
                self.builder.switch_to_block(fl);
                let target = self.iconst(*fallthrough);
                self.store_cpu(self.offsets.rip, target);
                self.machine_chain();
                Some(true)
            }
            // xj-to9.79: the run-time CPL <= IOPL test of CLI, STI, IN and
            // OUT (`interp::legacy::privilege::check`), read live
            // (decision-30 §7). A failing test defers before any effect: the
            // interpreter raises #GP(0) (SDM Vol 2A CLI, "Protected Mode
            // Exceptions") or, for IN and OUT, consults the I/O permission
            // bitmap (SDM Vol 1 §19.5.2; 80386 PRM §8.3.2 pp. 8-5-6).
            IrOp::Legacy(LegacyOp::Privileged { .. }) => {
                use x86jit_core::CpuState;
                let cpl = self.builder.ins().uload8(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.cpu,
                    (std::mem::offset_of!(CpuState, legacy)
                        + std::mem::offset_of!(x86jit_core::legacy::LegacyCpuState, cpl))
                        as i32,
                );
                let rflags = self.builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.cpu,
                    std::mem::offset_of!(CpuState, rflags_system) as i32,
                );
                let iopl = self.builder.ins().ushr_imm_s(rflags, 12);
                let iopl = self.builder.ins().band_imm_s(iopl, 3);
                let deferred = self
                    .builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, cpl, iopl);
                self.machine_defer_if(deferred);
                Some(false)
            }
            // CLI and STI (SDM Vol 2A CLI; Vol 2B §4.3 STI). An STI that
            // sets IF arms its shadow: interrupts are recognized after the
            // next instruction, so the block returns to the dispatcher with
            // the interpreted walk's outcome (`RET_MACHINE_BOUNDARY`).
            IrOp::SetIf { value } => {
                let old = self.load_flag(IF_FLAG);
                let new = self.builder.ins().iconst(types::I8, i64::from(*value));
                self.store_flag(IF_FLAG, new);
                if *value {
                    let armed = self.builder.ins().icmp_imm_s(IntCC::Equal, old, 0);
                    let bits = self.iconst(abi::BOUNDARY_ARM_STI);
                    self.machine_boundary_if(armed, bits);
                }
                Some(false)
            }
            // IN and OUT (SDM Vol 2A IN; Vol 2B §4.3 OUT): a port an
            // in-process device serves completes here (`machine_port`);
            // anything else defers, and the interpreter issues the exit.
            IrOp::PortIo {
                port,
                value,
                size,
                dir_out,
            } => {
                let port = self.val(*port);
                let port = self.builder.ins().band_imm_s(port, 0xffff);
                let value = self.val(*value);
                let ip = self.iconst(self.cur_addr);
                self.store_mem(std::mem::offset_of!(MemCtx, machine_value) as i32, ip);
                let meta = self.iconst(u64::from(*size) | (u64::from(*dir_out) << 8));
                let call = self.call_helper(
                    self.helpers.machine_port,
                    &[self.cpu, self.mem, port, value, meta],
                );
                let status = self.builder.inst_results(call)[0];
                let deferred =
                    self.builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, status, abi::ACCESS_DONE as i64);
                self.machine_defer_if(deferred);
                if !*dir_out {
                    // `Vcpu::complete_port_in`: the accumulator of the size.
                    let answer = self.load_mem(std::mem::offset_of!(MemCtx, machine_value) as i32);
                    self.write_gpr(RAX, answer, *size);
                }
                Some(false)
            }
            IrOp::Legacy(LegacyOp::Leave { size }) => {
                self.machine_leave(*size);
                Some(false)
            }
            IrOp::Legacy(LegacyOp::Flags { size, pop: false }) => {
                self.machine_pushf(*size);
                Some(false)
            }
            IrOp::Legacy(LegacyOp::Flags { size, pop: true }) => {
                self.machine_popf(*size);
                Some(false)
            }
            // xj-to9.76: MOVS, STOS and LODS, the one instruction of a string
            // singleton. The helper runs its elements within the turn's budget
            // (`jit_abi::machine::machine_string`) and reports their steps;
            // RIP holds the successor once the string completed, else the
            // instruction (SDM Vol 2B REP: an interrupted string resumes at
            // the instruction with its registers updated).
            op @ IrOp::Legacy(LegacyOp::String { .. }) => {
                let mut meta =
                    x86jit_core::jit_abi::machine::string_meta(op).expect("a lowered string op");
                meta |= u64::from(self.machine.as_ref().unwrap().segmented) << 22;
                self.sync_guest_fault_state();
                let ip = self.iconst(self.cur_addr);
                self.store_mem(std::mem::offset_of!(MemCtx, machine_value) as i32, ip);
                let meta = self.iconst(meta);
                let config = self.iconst(config);
                let call = self.call_memory_helper(
                    self.helpers.machine_string,
                    &[self.cpu, self.mem, meta, config],
                    Some(GuestAccessKind::ReadWrite),
                );
                let retired = self.builder.inst_results(call)[0];
                self.reload_gprs();
                let end = self.iconst(self.guest_end);
                let start = self.iconst(self.cur_addr);
                let rip = self.builder.ins().select(retired, end, start);
                self.store_cpu(self.offsets.rip, rip);
                let slot = (self.alloc_slot)();
                let slot = self.iconst(slot);
                self.store_mem(std::mem::offset_of!(MemCtx, link_slot) as i32, slot);
                self.ret(x86jit_core::jit_abi::RET_MACHINE_STRING);
                Some(true)
            }
            _ => None,
        }
    }

    /// LOOP, LOOPE, LOOPNE or JECXZ/JCXZ with a `width`-byte count (CX or
    /// ECX), as the interpreter's `execute_loop`: the count and the branch.
    /// Each target is a static exit. With `check` (a Checked block, J5e) a
    /// taken target past the live CS limit defers before the count commit
    /// (`interp::legacy::loop_ip`; SDM Vol 2A LOOP/LOOPcc, "Operation").
    fn machine_loop(
        &mut self,
        kind: x86jit_core::ir::LoopKind,
        width: u8,
        taken: u64,
        next: u64,
        check: bool,
    ) {
        use x86jit_core::ir::LoopKind;
        let mask = if width == 2 { 0xffff } else { 0xffff_ffff };
        let ecx = self.read_gpr(1);
        let count = self.builder.ins().band_imm_s(ecx, mask);
        let (take, less) = if matches!(kind, LoopKind::Jcxz) {
            (self.builder.ins().icmp_imm_s(IntCC::Equal, count, 0), None)
        } else {
            let less = self.builder.ins().iadd_imm_s(count, -1);
            let less = self.builder.ins().band_imm_s(less, mask);
            let more = self.builder.ins().icmp_imm_s(IntCC::NotEqual, less, 0);
            let take = match kind {
                LoopKind::Loope => {
                    let zf = self.eval_cond(Cond::Eq);
                    self.builder.ins().band(more, zf)
                }
                LoopKind::Loopne => {
                    let nz = self.eval_cond(Cond::Ne);
                    self.builder.ins().band(more, nz)
                }
                _ => more,
            };
            (take, Some(less))
        };
        if check {
            let refused = self.machine_code_target(taken);
            let refused = self.builder.ins().band(refused, take);
            self.machine_defer_if(refused);
        }
        if let Some(less) = less {
            self.write_gpr(1, less, width);
        }
        let tk = self.builder.create_block();
        let fl = self.builder.create_block();
        self.builder.ins().brif(take, tk, &[], fl, &[]);
        self.builder.seal_block(tk);
        self.builder.seal_block(fl);
        self.builder.switch_to_block(tk);
        let target = self.iconst(taken);
        self.store_cpu(self.offsets.rip, target);
        self.machine_chain();
        self.builder.switch_to_block(fl);
        let target = self.iconst(next);
        self.store_cpu(self.offsets.rip, target);
        self.machine_chain();
    }

    /// The live CS check of a near transfer's constant `target` in a Checked
    /// block (decision-34 §3, J5e): the interpreter's `target`, a one-byte
    /// execute check of `legacy::access` on CS. Real mode checks the
    /// unusable marker and the limit; a V86 CS cache is the fixed 9Bh form
    /// with a FFFFh limit (`legacy::virtual8086_context`), for which the
    /// rule is the same. Returns an I8 set when the transfer must defer.
    fn machine_code_target(&mut self, target: u64) -> Value {
        let (limit, unusable) = self.machine_segment_bounds(x86jit_core::legacy::SegmentId::Cs);
        let beyond = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, limit, target as i64);
        let unusable = self.builder.ins().icmp_imm_s(IntCC::NotEqual, unusable, 0);
        self.builder.ins().bor(beyond, unusable)
    }

    /// The live limit and unusable marker of `segment`'s cache, zero-extended.
    fn machine_segment_bounds(
        &mut self,
        segment: x86jit_core::legacy::SegmentId,
    ) -> (Value, Value) {
        let field = |f: usize| Self::machine_cache_field(segment, f);
        let limit = self.builder.ins().uload32(
            MemFlagsData::trusted(),
            self.cpu,
            field(std::mem::offset_of!(
                x86jit_core::legacy::SegmentCache,
                limit
            )),
        );
        let unusable = self.builder.ins().uload8(
            types::I64,
            MemFlagsData::trusted(),
            self.cpu,
            field(std::mem::offset_of!(
                x86jit_core::legacy::SegmentCache,
                unusable
            )),
        );
        (limit, unusable)
    }

    /// The `CpuState` offset of field `f` of `segment`'s cache.
    fn machine_cache_field(segment: x86jit_core::legacy::SegmentId, f: usize) -> i32 {
        use x86jit_core::legacy::{LegacyCpuState, SegmentCache};
        (std::mem::offset_of!(x86jit_core::CpuState, legacy)
            + std::mem::offset_of!(LegacyCpuState, segments)
            + segment as usize * std::mem::size_of::<SegmentCache>()
            + f) as i32
    }

    /// A big-real `Address` (decision-34 §3, J5e): `legacy::access` with
    /// CR0.PE clear, which checks no rights and no expand-down (SDM Vol 3B
    /// §23.1.1; decision-18 §1, the retained limit): the live cache usable
    /// and the whole operand within its limit, else a defer and the
    /// interpreter's #GP or #SS (80386 PRM §14.6 Table 14-1). Linear =
    /// base + offset mod 2^32.
    fn machine_real_address(
        &mut self,
        segment: x86jit_core::legacy::SegmentId,
        offset: Value,
        bytes: u8,
    ) -> Value {
        let (limit, unusable) = self.machine_segment_bounds(segment);
        let base = self.builder.ins().uload32(
            MemFlagsData::trusted(),
            self.cpu,
            Self::machine_cache_field(
                segment,
                std::mem::offset_of!(x86jit_core::legacy::SegmentCache, base),
            ),
        );
        let last = self
            .builder
            .ins()
            .iadd_imm_s(offset, i64::from(bytes.saturating_sub(1)));
        let beyond = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, last, limit);
        let unusable = self.builder.ins().icmp_imm_s(IntCC::NotEqual, unusable, 0);
        let refused = self.builder.ins().bor(beyond, unusable);
        self.machine_defer_if(refused);
        let linear = self.builder.ins().iadd(base, offset);
        self.builder.ins().band_imm_s(linear, 0xffff_ffff)
    }

    /// A Segmented operand of `bytes` at `offset` checked against the live
    /// cache of `segment` (decision-34 §3, J5a): `legacy::access` with
    /// CR0.PE set, op for op (SDM Vol 3A §§3.4.5.1, 6.3-6.4 pp. 3-13,
    /// 6-4-6-5; 80386 PRM §§6.3.1.1-6.3.1.2 pp. 6-3-6-5). The passing case
    /// of a usable expand-up data segment (readable, writable for a write)
    /// or, for an execute check, a usable code segment, whose limit holds
    /// the whole operand, is tested inline (`legacy::expand_up_access`);
    /// every other cache takes a cold block with the whole rule: the
    /// unusable marker; a read needs data or readable code, a write
    /// writable data, an execute code; expand-down data (E set) needs
    /// `offset > limit` and `offset + size - 1 <= (B ? FFFFFFFFh : FFFFh)`,
    /// anything else `offset + size - 1 <= limit`. A refusal defers before
    /// any effect, and the interpreter raises #GP(0) or #SS(0). Linear =
    /// base + offset mod 2^32.
    fn machine_segmented_address(
        &mut self,
        segment: x86jit_core::legacy::SegmentId,
        offset: Value,
        bytes: u8,
        access: x86jit_core::AccessKind,
    ) -> Value {
        use x86jit_core::legacy::SegmentCache;
        use x86jit_core::AccessKind;
        let field = |f: usize| Self::machine_cache_field(segment, f);
        let base = self.builder.ins().uload32(
            MemFlagsData::trusted(),
            self.cpu,
            field(std::mem::offset_of!(SegmentCache, base)),
        );
        let limit = self.builder.ins().uload32(
            MemFlagsData::trusted(),
            self.cpu,
            field(std::mem::offset_of!(SegmentCache, limit)),
        );
        // The attributes in bits 15:0, the unusable marker in 23:16 and the
        // reserved byte, which the rule does not read, in 31:24.
        let tag = self.builder.ins().uload32(
            MemFlagsData::trusted(),
            self.cpu,
            field(std::mem::offset_of!(SegmentCache, attributes)),
        );
        let last = self
            .builder
            .ins()
            .iadd_imm_s(offset, i64::from(bytes.saturating_sub(1)));
        // Type bits 3:1 (code, expand-down or readable, writable) and the
        // unusable marker of the inline passing case.
        let (mask, want) = match access {
            AccessKind::Read => (0xff_000c, 0),
            AccessKind::Write => (0xff_000e, 2),
            AccessKind::Execute => (0xff_0008, 8),
        };
        let kind = self.builder.ins().band_imm_s(tag, mask);
        let right = self.builder.ins().icmp_imm_s(IntCC::Equal, kind, want);
        let within = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, last, limit);
        let fast = self.builder.ins().band(right, within);
        let slow = self.builder.create_block();
        let join = self.builder.create_block();
        self.builder.ins().brif(fast, join, &[], slow, &[]);
        self.builder.seal_block(slow);
        self.builder.switch_to_block(slow);
        self.builder.set_cold_block(slow);
        let unusable = self.builder.ins().band_imm_s(tag, 0xff_0000);
        let unusable = self.builder.ins().icmp_imm_s(IntCC::NotEqual, unusable, 0);
        let wrong = match access {
            // Code without the readable bit.
            AccessKind::Read => {
                let kind = self.builder.ins().band_imm_s(tag, 0xa);
                self.builder.ins().icmp_imm_s(IntCC::Equal, kind, 0x8)
            }
            // Anything but writable data.
            AccessKind::Write => {
                let kind = self.builder.ins().band_imm_s(tag, 0xa);
                self.builder.ins().icmp_imm_s(IntCC::NotEqual, kind, 0x2)
            }
            AccessKind::Execute => {
                let kind = self.builder.ins().band_imm_s(tag, 0x8);
                self.builder.ins().icmp_imm_s(IntCC::Equal, kind, 0)
            }
        };
        let down = self.builder.ins().band_imm_s(tag, 0xc);
        let down = self.builder.ins().icmp_imm_s(IntCC::Equal, down, 0x4);
        let big = self.builder.ins().band_imm_s(tag, 0x4000);
        let small = self.iconst(0xffff);
        let wide = self.iconst(u64::from(u32::MAX));
        let bound = self.builder.ins().select(big, wide, small);
        let up_beyond = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, last, limit);
        let below = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, offset, limit);
        let above = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, last, bound);
        let down_beyond = self.builder.ins().bor(below, above);
        let beyond = self.builder.ins().select(down, down_beyond, up_beyond);
        let refused = self.builder.ins().bor(unusable, wrong);
        let refused = self.builder.ins().bor(refused, beyond);
        self.machine_defer_if(refused);
        self.builder.ins().jump(join, &[]);
        self.builder.seal_block(join);
        self.builder.switch_to_block(join);
        let linear = self.builder.ins().iadd(base, offset);
        self.builder.ins().band_imm_s(linear, 0xffff_ffff)
    }

    /// A CS operand of a Segmented block (decision-34 §3, J5a): the lift's
    /// baked proof (`legacy::SegmentAccessProof`, built from the CS cache
    /// the unit's key names) as constants, `(lower, upper, base)`: the
    /// operand starts at or above `lower` (`u64::MAX` when the cached
    /// rights refuse the access, a read of execute-only code) and ends at or
    /// below `upper`, else a defer and the interpreter's #GP(0). Linear =
    /// base + offset mod 2^32.
    fn machine_baked_address(
        &mut self,
        (lower, upper, base): (u64, u32, u32),
        offset: Value,
        bytes: u8,
    ) -> Value {
        let last = self
            .builder
            .ins()
            .iadd_imm_s(offset, i64::from(bytes.saturating_sub(1)));
        let beyond =
            self.builder
                .ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThan, last, i64::from(upper));
        let refused = if lower == 0 {
            beyond
        } else {
            let below =
                self.builder
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, offset, lower as i64);
            self.builder.ins().bor(below, beyond)
        };
        self.machine_defer_if(refused);
        let linear = self.builder.ins().iadd_imm_s(offset, i64::from(base));
        self.builder.ins().band_imm_s(linear, 0xffff_ffff)
    }

    /// A V86 `Address` (decision-34 §3, J5e): `legacy::virtual8086_access`,
    /// the whole operand within FFFFh (80386 PRM §15.1.2 p. 15-2; SDM Vol 3B
    /// §23.2 p. 23-5), else a defer and the interpreter's #GP or #SS; linear
    /// = (selector << 4) + offset, the selector read live.
    fn machine_v86_address(
        &mut self,
        segment: x86jit_core::legacy::SegmentId,
        offset: Value,
        bytes: u8,
    ) -> Value {
        use x86jit_core::legacy::SegmentId;
        self.machine_direct_gate(offset, bytes);
        let field = match segment {
            SegmentId::Cs => std::mem::offset_of!(x86jit_core::CpuState, cs),
            SegmentId::Ds => std::mem::offset_of!(x86jit_core::CpuState, ds),
            SegmentId::Es => std::mem::offset_of!(x86jit_core::CpuState, es),
            SegmentId::Ss => std::mem::offset_of!(x86jit_core::CpuState, ss),
            SegmentId::Fs => std::mem::offset_of!(x86jit_core::CpuState, fs),
            SegmentId::Gs => std::mem::offset_of!(x86jit_core::CpuState, gs),
        } as i32;
        let selector =
            self.builder
                .ins()
                .uload16(types::I64, MemFlagsData::trusted(), self.cpu, field);
        let base = self.builder.ins().ishl_imm_s(selector, 4);
        self.builder.ins().iadd(base, offset)
    }

    /// The real-mode whole-operand gate of `size` bytes at `offset`
    /// (`interp::legacy::direct_stack_address`, the Direct
    /// `segment_access` arm): an operand past FFFFh defers before any
    /// effect, and the interpreter raises the fault.
    fn machine_direct_gate(&mut self, offset: Value, size: u8) {
        let last = 0x1_0000 - i64::from(size.max(1));
        let deferred = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThan, offset, last);
        self.machine_defer_if(deferred);
    }

    /// A run-time `RET_MACHINE_BOUNDARY` after the block's one instruction,
    /// with outcome `bits`, in a cold block that ends.
    fn machine_boundary_if(&mut self, cond: Value, bits: Value) {
        let ok = self.begin_trap_fork(cond);
        let cold = self.builder.current_block().unwrap();
        self.builder.set_cold_block(cold);
        let end = self.iconst(self.guest_end);
        self.store_cpu(self.offsets.rip, end);
        self.store_mem(std::mem::offset_of!(MemCtx, machine_ordinal) as i32, bits);
        self.ret(RET_MACHINE_BOUNDARY);
        self.builder.switch_to_block(ok);
    }

    /// The flat stack operand at `sp` of `size` bytes: the whole-operand
    /// check of a Flat32 push or pop (`interp::legacy::flat32_address`); an
    /// operand past FFFFFFFFh defers and the interpreter raises #SS.
    fn machine_stack_check(&mut self, sp: Value, size: u8) {
        let last = u64::from(u32::MAX) - u64::from(size - 1);
        let deferred = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThan, sp, last as i64);
        self.machine_defer_if(deferred);
    }

    // SDM Vol 2A §3.3 LEAVE: SS.B selects the stack offset width,
    // independently of the operand size. Keep both commits after the read,
    // as the interpreted helper does (decision-30 §3).
    fn machine_leave(&mut self, size: u8) {
        use x86jit_core::{legacy::SegmentId, AccessKind};
        let machine = self.machine.as_ref().unwrap();
        // Checked blocks hold no LEAVE (`checked_ordinary`).
        debug_assert!(!machine.checked);
        let (direct, segmented, stack_bytes, config) = (
            machine.direct,
            machine.segmented,
            machine.stack_bytes,
            machine.config,
        );
        let bp = self.read_gpr(RBP);
        let mask = if stack_bytes == 2 {
            0xffff
        } else {
            0xffff_ffff
        };
        let offset = self.builder.ins().band_imm_s(bp, mask);
        let address = if direct {
            self.machine_v86_address(SegmentId::Ss, offset, size)
        } else if segmented {
            self.machine_segmented_address(SegmentId::Ss, offset, size, AccessKind::Read)
        } else {
            self.machine_stack_check(offset, size);
            offset
        };
        let value = if config & abi::CONFIG_ROUTED == 0 {
            self.machine_inline_load(address, size, config)
        } else {
            self.machine_helper_load(address, size, config)
        };
        let next = self.builder.ins().iadd_imm_s(offset, i64::from(size));
        self.write_gpr(RSP, next, stack_bytes);
        self.write_gpr(RBP, value, size);
    }

    fn machine_alignment_gate(&mut self) {
        use x86jit_core::CpuState;
        let legacy = std::mem::offset_of!(CpuState, legacy);
        let cr0 = self.builder.ins().uload32(
            MemFlagsData::trusted(),
            self.cpu,
            (legacy + std::mem::offset_of!(x86jit_core::legacy::LegacyCpuState, cr0)) as i32,
        );
        let rflags = self.builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.cpu,
            std::mem::offset_of!(CpuState, rflags_system) as i32,
        );
        let both = self.builder.ins().band(cr0, rflags);
        let ac = self.builder.ins().band_imm_s(both, 1 << 18);
        let deferred = self.builder.ins().icmp_imm_s(IntCC::NotEqual, ac, 0);
        self.machine_defer_if(deferred);
    }

    /// PUSHF/PUSHFD with a flat stack or V86 SS (SDM Vol 2B §4.3
    /// PUSHF; Vol 3B §23.2.7): the interpreter's image (`machine_pushf`), stored at
    /// ESP - size, then ESP written, its only commit after the store.
    fn machine_pushf(&mut self, size: u8) {
        self.sync_guest_fault_state();
        let call = self.call_helper(self.helpers.machine_pushf, &[self.cpu, self.mem]);
        let image = self.builder.inst_results(call)[0];
        let esp = self.read_gpr(RSP);
        let sp = self.builder.ins().iadd_imm_s(esp, -i64::from(size));
        let stack_bytes = self.machine.as_ref().unwrap().stack_bytes;
        let mask = if stack_bytes == 2 {
            0xffff
        } else {
            0xffff_ffff
        };
        let sp = self.builder.ins().band_imm_s(sp, mask);
        let address = self.machine_flags_address(sp, size, true);
        let config = self.machine.as_ref().unwrap().config;
        let stopped = if config & abi::CONFIG_ROUTED == 0 {
            self.machine_inline_store(address, image, size, config)
        } else {
            self.machine_helper_store(address, image, size, config)
        };
        let machine = self.machine.as_mut().unwrap();
        machine.stored = true;
        let stop = machine.stop;
        let before = self.builder.use_var(stop);
        let after = self.builder.ins().bor(before, stopped);
        self.builder.def_var(stop, after);
        self.write_gpr(RSP, sp, stack_bytes);
    }

    /// POPF/POPFD with a flat stack or V86 SS (SDM Vol 2B §4.3
    /// POPF; Vol 3B §23.2.7): the read at ESP, the interpreter's flag load
    /// (`machine_popf`), then ESP + size. A load that set IF, changed a
    /// system flag or IOPL returns `RET_MACHINE_BOUNDARY` with its outcome.
    fn machine_popf(&mut self, size: u8) {
        let esp = self.read_gpr(RSP);
        let stack_bytes = self.machine.as_ref().unwrap().stack_bytes;
        let mask = if stack_bytes == 2 {
            0xffff
        } else {
            0xffff_ffff
        };
        let sp = self.builder.ins().band_imm_s(esp, mask);
        let address = self.machine_flags_address(sp, size, false);
        let config = self.machine.as_ref().unwrap().config;
        let image = if config & abi::CONFIG_ROUTED == 0 {
            self.machine_inline_load(address, size, config)
        } else {
            self.machine_helper_load(address, size, config)
        };
        self.sync_guest_fault_state();
        let width = self.iconst(u64::from(size));
        let call = self.call_helper(
            self.helpers.machine_popf,
            &[self.cpu, self.mem, image, width],
        );
        let status = self.builder.inst_results(call)[0];
        let next = self.builder.ins().iadd_imm_s(sp, i64::from(size));
        let next = self.builder.ins().band_imm_s(next, mask);
        self.write_gpr(RSP, next, stack_bytes);
        let boundary = self.builder.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
        let bits = self.builder.ins().band_imm_s(
            status,
            (abi::BOUNDARY_ARM_STI | abi::BOUNDARY_CONTEXT) as i64,
        );
        self.machine_boundary_if(boundary, bits);
    }

    /// SDM Vol 3B §23.2.7; 80386 PRM §15.1.2: V86 flag transfers
    /// use the live SS paragraph and the whole-operand 64 KiB bound.
    fn machine_flags_address(&mut self, sp: Value, size: u8, write: bool) -> Value {
        if self.machine.as_ref().unwrap().segmented {
            // SDM Vol 2B §4.3 PUSHF/POPF: SS.B selects SP/ESP; the
            // whole operand must pass SS rights and limit checks (§6.3, Vol 3A).
            if self.machine.as_ref().unwrap().context.cpl == 3 {
                self.machine_alignment_gate();
            }
            self.machine_segmented_address(
                x86jit_core::SegmentId::Ss,
                sp,
                size,
                if write {
                    x86jit_core::AccessKind::Write
                } else {
                    x86jit_core::AccessKind::Read
                },
            )
        } else if self.machine.as_ref().unwrap().v86 || self.machine.as_ref().unwrap().direct {
            // SDM Vol 3B §23.1.1: real-mode SS supplies the paragraph base
            // and the whole operand must fit within FFFFh, as in V86.
            self.machine_v86_address(x86jit_core::legacy::SegmentId::Ss, sp, size)
        } else {
            self.machine_stack_check(sp, size);
            sp
        }
    }

    fn machine_far(&mut self, meta: u64, ip: Option<Val>, cs: Option<Val>) {
        let meta = self.iconst(meta);
        let ip = match ip {
            Some(value) => self.val(value),
            None => self.iconst(0),
        };
        let cs = match cs {
            Some(value) => self.val(value),
            None => self.iconst(0),
        };
        let config = self.iconst(self.machine.as_ref().unwrap().config);
        self.sync_guest_fault_state();
        let call = self.call_helper(
            self.helpers.machine_far,
            &[self.cpu, self.mem, meta, ip, cs, config],
        );
        let status = self.builder.inst_results(call)[0];
        let refused = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::Equal, status, abi::ACCESS_DEFER as i64);
        self.machine_defer_if(refused);
        self.reload_gprs();
        let slot_addr = (self.alloc_slot)();
        let slot = self.iconst(slot_addr);
        let entry = self.load_slot(slot);
        self.store_mem(x86jit_core::jit_abi::MEMCTX_LINK_SLOT, slot);
        self.store_mem(x86jit_core::jit_abi::MEMCTX_NEXT_ENTRY, entry);
        let far = self.iconst(abi::FAR_TRANSFER);
        self.store_mem(std::mem::offset_of!(MemCtx, machine_ordinal) as i32, far);
        self.ret(x86jit_core::jit_abi::RET_LINK);
    }

    /// A static exit (decision-31 §2.1): RIP holds the target; chain through
    /// a fresh link slot. After a segment load, the context exit instead.
    fn machine_chain(&mut self) {
        if self.machine.as_ref().unwrap().loaded {
            self.machine_context_exit();
            return;
        }
        let slot = (self.alloc_slot)();
        self.chain_or_link(slot);
    }

    /// The block's fall-through exit: RIP holds its end (decision-31 §3).
    pub(super) fn machine_fallthrough(&mut self) {
        self.machine_chain();
    }

    /// Decision-34 §5 (J5b): the completion of a block that loaded a data
    /// segment. RIP holds the successor; the block returns
    /// `RET_MACHINE_BOUNDARY` with `BOUNDARY_CONTEXT`. The dispatcher
    /// reselects before the next turn, or proves its selected identity
    /// unchanged by comparing it with the live state.
    fn machine_context_exit(&mut self) {
        let machine = self.machine.as_ref().unwrap();
        let bits = if machine.checked && !machine.paged {
            // Unpaged Checked reloads can change the class. Paged V86
            // reloads install its fixed caches and preserve its class.
            abi::BOUNDARY_CONTEXT
        } else {
            abi::BOUNDARY_CONTEXT | abi::BOUNDARY_SEGMENT_LOAD
        };
        // SS can change a baked stack proof even when its class and B bit
        // stay the same. Only an identical SS image avoids reselection.
        let bits = match machine.ss_boundary {
            Some(bits) => bits,
            None => self.iconst(bits),
        };
        self.store_mem(std::mem::offset_of!(MemCtx, machine_ordinal) as i32, bits);
        self.ret(RET_MACHINE_BOUNDARY);
    }

    fn machine_ss_image(&mut self) -> [Value; 3] {
        use x86jit_core::{CpuState, SegmentId};
        let cache = Self::machine_cache_field(SegmentId::Ss, 0);
        [
            self.builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), self.cpu, cache),
            self.builder
                .ins()
                .uload32(MemFlagsData::trusted(), self.cpu, cache + 8),
            self.builder.ins().uload16(
                types::I64,
                MemFlagsData::trusted(),
                self.cpu,
                std::mem::offset_of!(CpuState, ss) as i32,
            ),
        ]
    }

    /// The J1 load: the checked helper, a defer when it refuses.
    fn machine_helper_load(&mut self, addr: Value, size: u8, config: u64) -> Value {
        let ip = self.iconst(self.cur_addr);
        self.store_mem(std::mem::offset_of!(MemCtx, machine_value) as i32, ip);
        let size = self.iconst(u64::from(size));
        let config = self.iconst(config);
        let call = self.call_memory_helper(
            self.helpers.machine_load,
            &[self.cpu, self.mem, addr, size, config],
            Some(GuestAccessKind::Read),
        );
        let status = self.builder.inst_results(call)[0];
        let deferred =
            self.builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, status, abi::ACCESS_DONE as i64);
        self.machine_defer_if(deferred);
        self.load_mem(std::mem::offset_of!(MemCtx, machine_value) as i32)
    }

    /// The J1 store: the checked helper, a defer when it refuses. Returns an
    /// I8 that is set when the helper reported `ACCESS_STOP`.
    fn machine_helper_store(&mut self, addr: Value, value: Value, size: u8, config: u64) -> Value {
        let ip = self.iconst(self.cur_addr);
        self.store_mem(std::mem::offset_of!(MemCtx, machine_value) as i32, ip);
        let size = self.iconst(u64::from(size));
        let config = self.iconst(config);
        let call = self.call_memory_helper(
            self.helpers.machine_store,
            &[self.cpu, self.mem, addr, size, value, config],
            Some(GuestAccessKind::Write),
        );
        let status = self.builder.inst_results(call)[0];
        let deferred =
            self.builder
                .ins()
                .icmp_imm_s(IntCC::Equal, status, abi::ACCESS_DEFER as i64);
        self.machine_defer_if(deferred);
        self.builder
            .ins()
            .icmp_imm_s(IntCC::Equal, status, abi::ACCESS_STOP as i64)
    }

    /// Decision-30 §4: the slot of `addr`'s page in the vCPU's compiled TLB
    /// view, and whether `tag_offset`'s tag names that page with the whole
    /// `size`-byte access inside it.
    fn machine_probe(&mut self, addr: Value, size: u8, tag_offset: i32) -> (Value, Value) {
        let page = self.builder.ins().ushr_imm_s(addr, 12);
        let index = self
            .builder
            .ins()
            .band_imm_s(page, (abi::TLB_SLOTS - 1) as i64);
        let offset = self.builder.ins().ishl_imm_s(index, abi::ENTRY_SHIFT);
        let tlb = self.load_mem(std::mem::offset_of!(MemCtx, ret_stack) as i32);
        let entry = self.builder.ins().iadd(tlb, offset);
        let tag = self
            .builder
            .ins()
            .uload32(MemFlagsData::trusted(), entry, tag_offset);
        let want = self.builder.ins().iadd_imm_s(page, 1);
        let hit = self.builder.ins().icmp(IntCC::Equal, tag, want);
        let within = self.builder.ins().band_imm_s(addr, 0xfff);
        let inside = self.builder.ins().icmp_imm_s(
            IntCC::UnsignedLessThanOrEqual,
            within,
            0x1000 - i64::from(size),
        );
        let ok = self.builder.ins().band(hit, inside);
        (entry, ok)
    }

    /// A load through the view, the helper on a miss or a page-crossing access.
    ///
    /// Omitted flags stay omitted (xj-to9.93): neither path exposes EFLAGS
    /// but through an exit, which recovers them. The access cannot host-fault
    /// (`Translator::host_fault_sync`), and its helper reads none of the six.
    fn machine_inline_load(&mut self, addr: Value, size: u8, config: u64) -> Value {
        let tag = self.machine.as_ref().unwrap().tags.0;
        let (entry, ok) = self.machine_probe(addr, size, tag);
        let fast = self.builder.create_block();
        let slow = self.builder.create_block();
        let join = self.builder.create_block();
        self.builder.append_block_param(join, types::I64);
        self.builder.set_cold_block(slow);
        self.builder.ins().brif(ok, fast, &[], slow, &[]);
        self.builder.seal_block(fast);
        self.builder.seal_block(slow);
        self.builder.switch_to_block(fast);
        let addend = self.builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            entry,
            abi::ENTRY_ADDEND,
        );
        let host = self.builder.ins().iadd(addend, addr);
        let value = self.load_guest(host, size);
        self.builder.ins().jump(join, &[value.into()]);
        self.builder.switch_to_block(slow);
        let value = self.machine_helper_load(addr, size, config);
        self.builder.ins().jump(join, &[value.into()]);
        self.builder.seal_block(join);
        self.builder.switch_to_block(join);
        self.builder.block_params(join)[0]
    }

    /// A store through the view, then the store barrier: the frame's live
    /// code-tag bit, or any watched page, calls `machine_note`, whose status
    /// may stop the block after this instruction. The helper on a miss.
    /// Omitted flags stay omitted, as for a load; the barrier's
    /// `machine_note` reads none of the six either.
    fn machine_inline_store(&mut self, addr: Value, value: Value, size: u8, config: u64) -> Value {
        let tag = self.machine.as_ref().unwrap().tags.1;
        let (entry, ok) = self.machine_probe(addr, size, tag);
        let fast = self.builder.create_block();
        let slow = self.builder.create_block();
        let note = self.builder.create_block();
        let join = self.builder.create_block();
        self.builder.append_block_param(join, types::I8);
        self.builder.set_cold_block(slow);
        self.builder.set_cold_block(note);
        self.builder.ins().brif(ok, fast, &[], slow, &[]);
        self.builder.seal_block(fast);
        self.builder.seal_block(slow);
        self.builder.switch_to_block(fast);
        let addend = self.builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            entry,
            abi::ENTRY_ADDEND,
        );
        let host = self.builder.ins().iadd(addend, addr);
        self.store_guest(host, value, size);
        // Code tag: the frame's live bit, read after the store as the
        // Application barrier reads its watermark.
        let word_ptr = self.builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            entry,
            abi::ENTRY_TAG_WORD,
        );
        let word = self
            .builder
            .ins()
            .atomic_load(types::I64, MemFlagsData::trusted(), word_ptr);
        let bit = self
            .builder
            .ins()
            .uload32(MemFlagsData::trusted(), entry, abi::ENTRY_TAG_BIT);
        let shifted = self.builder.ins().ushr(word, bit);
        let code = self.builder.ins().band_imm_s(shifted, 1);
        let watch_ptr = self.load_mem(MEMCTX_WATCH_COUNT_PTR);
        let watched = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), watch_ptr, 0);
        let either = self.builder.ins().bor(code, watched);
        let clear = self.builder.ins().iconst(types::I8, 0);
        self.builder
            .ins()
            .brif(either, note, &[], join, &[clear.into()]);
        self.builder.seal_block(note);
        self.builder.switch_to_block(note);
        let frame = self
            .builder
            .ins()
            .uload32(MemFlagsData::trusted(), entry, abi::ENTRY_FRAME);
        let base = self.builder.ins().ishl_imm_s(frame, 12);
        let within = self.builder.ins().band_imm_s(addr, 0xfff);
        let physical = self.builder.ins().bor(base, within);
        let width = self.iconst(u64::from(size));
        let call = self.call_helper(
            self.helpers.machine_note,
            &[self.cpu, self.mem, physical, width],
        );
        let status = self.builder.inst_results(call)[0];
        let stopped = self
            .builder
            .ins()
            .icmp_imm_s(IntCC::Equal, status, abi::ACCESS_STOP as i64);
        self.builder.ins().jump(join, &[stopped.into()]);
        self.builder.switch_to_block(slow);
        let stopped = self.machine_helper_store(addr, value, size, config);
        self.builder.ins().jump(join, &[stopped.into()]);
        self.builder.seal_block(join);
        self.builder.switch_to_block(join);
        self.builder.block_params(join)[0]
    }

    /// Write `segment`'s selector register (the low 16 bits of `value`).
    fn machine_store_selector(&mut self, segment: x86jit_core::legacy::SegmentId, value: Value) {
        use x86jit_core::legacy::SegmentId;
        use x86jit_core::CpuState;
        let offset = match segment {
            SegmentId::Cs => std::mem::offset_of!(CpuState, cs),
            SegmentId::Ds => std::mem::offset_of!(CpuState, ds),
            SegmentId::Es => std::mem::offset_of!(CpuState, es),
            SegmentId::Ss => std::mem::offset_of!(CpuState, ss),
            SegmentId::Fs => std::mem::offset_of!(CpuState, fs),
            SegmentId::Gs => std::mem::offset_of!(CpuState, gs),
        } as i32;
        self.builder
            .ins()
            .istore16(MemFlagsData::trusted(), value, self.cpu, offset);
    }

    /// A selector register (ES, CS, SS, DS, FS, GS by `index`), read live.
    fn machine_selector(&mut self, dst: u32, index: u8) {
        use x86jit_core::CpuState;
        let offset = match index {
            0 => std::mem::offset_of!(CpuState, es),
            1 => std::mem::offset_of!(CpuState, cs),
            2 => std::mem::offset_of!(CpuState, ss),
            3 => std::mem::offset_of!(CpuState, ds),
            4 => std::mem::offset_of!(CpuState, fs),
            _ => std::mem::offset_of!(CpuState, gs),
        } as i32;
        let value =
            self.builder
                .ins()
                .uload16(types::I64, MemFlagsData::trusted(), self.cpu, offset);
        self.set(dst, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cranelift::codegen::ir::{InstructionData, Opcode, Signature};
    use cranelift::codegen::settings;
    use x86jit_core::ir::{FlagMask, MemOrder, MemoryAccess, Temp};
    use x86jit_core::jit_abi::cpu_offsets;
    use x86jit_core::legacy::{CpuGeneration, MachineContext, MachineRegime, SegmentId};
    use x86jit_core::{AccessKind, CpuMode, IrBlock, SegmentClass};

    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// The Flat32 Machine lift (`lift::legacy`) of `ADD EAX,1; MOV EDX,[ESI];
    /// MOV [ESI],EAX; DEC EDI; JNZ`: ADD's OF, SF, ZF, AF and PF are dead
    /// (DEC writes them before the JNZ reads ZF), its CF is live out (DEC
    /// leaves CF, SDM Vol 2A DEC, Flags Affected), and a load and a store,
    /// each behind its Flat32Address check, stand between them.
    fn block() -> IrBlock {
        let mut ops = Vec::new();
        let mut next: Temp = 0;
        let mut temp = || {
            next += 1;
            next - 1
        };
        let fault = MemoryAccess::new(4, false, false);
        let start = |ops: &mut Vec<IrOp>, at| ops.push(IrOp::InsnStart { guest_addr: at });
        let read = |ops: &mut Vec<IrOp>, dst, reg| ops.push(IrOp::ReadReg { dst, reg });
        let write = |ops: &mut Vec<IrOp>, reg, src| {
            ops.push(IrOp::WriteReg {
                reg,
                src: Val::Temp(src),
                size: 4,
            })
        };
        let address = |ops: &mut Vec<IrOp>, offset, dst, access| {
            ops.push(IrOp::And {
                dst: offset,
                a: Val::Temp(offset - 1),
                b: Val::Imm(0xffff_ffff),
                size: 8,
                set_flags: FlagMask::NONE,
            });
            ops.push(IrOp::Legacy(LegacyOp::Flat32Address {
                dst,
                segment: SegmentId::Ds,
                offset: Val::Temp(offset),
                bytes: 4,
                access,
            }));
        };
        // ADD EAX,1
        start(&mut ops, 0x1000);
        let (a, sum) = (temp(), temp());
        read(&mut ops, a, Reg::Rax);
        ops.push(IrOp::Add {
            dst: sum,
            a: Val::Temp(a),
            b: Val::Imm(1),
            size: 4,
            set_flags: FlagMask::ALL,
        });
        write(&mut ops, Reg::Rax, sum);
        // MOV EDX,[ESI]
        start(&mut ops, 0x1003);
        let (si, offset, linear, value) = (temp(), temp(), temp(), temp());
        read(&mut ops, si, Reg::Rsi);
        address(&mut ops, offset, linear, AccessKind::Read);
        ops.push(IrOp::Load {
            fault,
            dst: value,
            addr: Val::Temp(linear),
            size: 4,
        });
        write(&mut ops, Reg::Rdx, value);
        // MOV [ESI],EAX
        start(&mut ops, 0x1005);
        let (ax, si, offset, linear) = (temp(), temp(), temp(), temp());
        read(&mut ops, ax, Reg::Rax);
        read(&mut ops, si, Reg::Rsi);
        address(&mut ops, offset, linear, AccessKind::Write);
        ops.push(IrOp::Store {
            fault,
            addr: Val::Temp(linear),
            src: Val::Temp(ax),
            size: 4,
            order: MemOrder::None,
        });
        // DEC EDI
        start(&mut ops, 0x1007);
        let (di, less) = (temp(), temp());
        read(&mut ops, di, Reg::Rdi);
        ops.push(IrOp::Sub {
            dst: less,
            a: Val::Temp(di),
            b: Val::Imm(1),
            size: 4,
            set_flags: FlagMask::ALL_BUT_CF,
        });
        write(&mut ops, Reg::Rdi, less);
        // JNZ
        start(&mut ops, 0x1008);
        ops.push(IrOp::Branch {
            cond: Cond::Ne,
            taken: 0x1000,
            fallthrough: 0x100a,
        });
        IrBlock {
            ops,
            guest_start: 0x1000,
            temp_count: next,
            guest_len: 10,
            icount: 5,
            mode: CpuMode::Compat32,
            legacy_context: Some(MachineContext {
                segment_class: SegmentClass::Flat32,
                generation: CpuGeneration::I386,
                regime: MachineRegime::Protected,
                default_operand_bits: 32,
                default_address_bits: 32,
                stack_address_bits: 32,
                cpl: 0,
                paging_enabled: false,
            }),
            link_exit: true,
        }
    }

    /// The block above, translated as a compiled Machine block.
    fn machine_function(elision: bool, ir: &IrBlock) -> ir::Function {
        let isa = cranelift_native::builder()
            .unwrap()
            .finish(settings::Flags::new(settings::builder()))
            .unwrap();
        let mut func = ir::Function::new();
        func.signature = Signature::new(isa.default_call_conv());
        func.signature.params.push(AbiParam::new(types::I64));
        func.signature.params.push(AbiParam::new(types::I64));
        func.signature.returns.push(AbiParam::new(types::I64));
        let mut context = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut func, &mut context);
        let counter = &COUNTER as *const _ as u64;
        let mut sig = |params: usize, ret: bool| {
            let mut sig = Signature::new(isa.default_call_conv());
            sig.params
                .extend(std::iter::repeat_n(AbiParam::new(types::I64), params));
            if ret {
                sig.returns.push(AbiParam::new(types::I64));
            }
            builder.import_signature(sig)
        };
        let (six, seven, five, four) = (sig(6, true), sig(7, true), sig(5, true), sig(4, false));
        let mut helpers = Helpers::all_dummy(&mut || (six, 0, counter), (four, 0, counter));
        helpers.flag_elision = elision;
        helpers.machine_store = (seven, 0, counter, HelperFp::IntegerOnly);
        helpers.machine_note = (five, 0, counter, HelperFp::IntegerOnly);
        let mut slot = 0;
        let mut alloc = || {
            slot += 8;
            slot
        };
        let offsets = cpu_offsets();
        translate_machine_block(
            &mut builder,
            ir,
            &offsets,
            &mut alloc,
            helpers,
            MemConsistency::Fast,
            abi::access_config(u32::MAX, false, 0),
        );
        builder.finalize(isa.frontend_config());
        func
    }

    /// Stores of CF and OF to `CpuState` outside cold blocks: what the
    /// block's hot path materializes.
    fn hot_flag_stores(elision: bool) -> (usize, usize) {
        let func = machine_function(elision, &block());
        let offsets = cpu_offsets();
        let entry = func.layout.entry_block().unwrap();
        let cpu = func.dfg.block_params(entry)[0];
        let mut stores = (0, 0);
        for block in func.layout.blocks() {
            if func.layout.is_cold(block) {
                continue;
            }
            for inst in func.layout.block_insts(block) {
                if let InstructionData::Store {
                    opcode: Opcode::Store,
                    args,
                    offset,
                    ..
                } = func.dfg.insts[inst]
                {
                    if args[1] != cpu {
                        continue;
                    }
                    let offset = i32::from(offset);
                    stores.0 += usize::from(offset == offsets.cf);
                    stores.1 += usize::from(offset == offsets.of);
                }
            }
        }
        stores
    }

    /// xj-to9.93: a compiled Machine block computes no dead flag on its hot
    /// path. Elision crosses the Flat32Address checks, the inline load and
    /// the inline store, which leave ADD's dead flags to the cold exits that
    /// recover them; the live CF is still stored once.
    #[test]
    fn dead_flags_are_not_computed_across_machine_accesses() {
        // Without elision, ADD's and DEC's OF both reach CpuState.
        assert_eq!(hot_flag_stores(false), (1, 2));
        // With it, only DEC's OF and ADD's live CF do.
        assert_eq!(hot_flag_stores(true), (1, 1));
    }

    /// Hot-path loads of the flag byte at `offset` from `CpuState`.
    fn hot_flag_loads(func: &ir::Function, offset: i32) -> Vec<ir::Inst> {
        let entry = func.layout.entry_block().unwrap();
        let cpu = func.dfg.block_params(entry)[0];
        let mut loads = Vec::new();
        for block in func.layout.blocks() {
            if func.layout.is_cold(block) {
                continue;
            }
            for inst in func.layout.block_insts(block) {
                if let InstructionData::Load {
                    opcode: Opcode::Load,
                    arg,
                    offset: at,
                    ..
                } = func.dfg.insts[inst]
                {
                    if arg == cpu && i32::from(at) == offset {
                        loads.push(inst);
                    }
                }
            }
        }
        loads
    }

    /// xj-to9.97: the JNZ tests the ZF that DEC computed in the same block
    /// as an SSA value: no hot-path load of ZF from `CpuState` is left, the
    /// entry seed nothing reads included.
    #[test]
    fn jcc_reuses_the_zf_its_block_computed() {
        let func = machine_function(true, &block());
        assert!(hot_flag_loads(&func, cpu_offsets().zf).is_empty());
    }

    /// `DEC EDI` (every flag but CF, SDM Vol 2A DEC, Flags Affected); `JB`:
    /// the branch reads the CF the block entered with.
    fn entry_carry_block() -> IrBlock {
        let ops = vec![
            IrOp::InsnStart { guest_addr: 0x1000 },
            IrOp::ReadReg {
                dst: 0,
                reg: Reg::Rdi,
            },
            IrOp::Sub {
                dst: 1,
                a: Val::Temp(0),
                b: Val::Imm(1),
                size: 4,
                set_flags: FlagMask::ALL_BUT_CF,
            },
            IrOp::WriteReg {
                reg: Reg::Rdi,
                src: Val::Temp(1),
                size: 4,
            },
            IrOp::InsnStart { guest_addr: 0x1001 },
            IrOp::Branch {
                cond: Cond::Below,
                taken: 0x1000,
                fallthrough: 0x1003,
            },
        ];
        IrBlock {
            ops,
            guest_start: 0x1000,
            temp_count: 2,
            guest_len: 3,
            icount: 2,
            ..block()
        }
    }

    /// xj-to9.97: the seed of a flag read from block entry is a plain load
    /// of `CpuState` (not `readonly`, which would let Cranelift place it
    /// after the block's flag stores), and after Cranelift's optimization it
    /// still precedes every store to the flag bytes. The unused seeds are
    /// gone.
    #[test]
    fn entry_flag_seeds_stay_before_flag_stores() {
        let offsets = cpu_offsets();
        let func = machine_function(true, &entry_carry_block());
        let flags = [
            offsets.cf,
            offsets.pf_src,
            offsets.af_src,
            offsets.zf,
            offsets.sf,
            offsets.of,
        ];
        let seeds: Vec<_> = flags
            .iter()
            .map(|&offset| hot_flag_loads(&func, offset).len())
            .collect();
        assert_eq!(seeds, [1, 0, 0, 0, 0, 0], "only CF is read from entry");
        let isa = cranelift_native::builder()
            .unwrap()
            .finish(settings::Flags::new({
                let mut b = settings::builder();
                b.set("opt_level", "speed").unwrap();
                b
            }))
            .unwrap();
        let mut ctx = cranelift::codegen::Context::for_function(func);
        ctx.optimize(&*isa, &mut Default::default()).unwrap();
        let func = &ctx.func;
        let cpu = func.dfg.block_params(func.layout.entry_block().unwrap())[0];
        let mut stored = false;
        let mut seen = 0;
        // Layout order follows the hot path from the entry; a seed must come
        // before the first flag store and carry neither `readonly` nor
        // `can_move`.
        for block in func.layout.blocks() {
            if func.layout.is_cold(block) {
                continue;
            }
            for inst in func.layout.block_insts(block) {
                match func.dfg.insts[inst] {
                    InstructionData::Load {
                        opcode: Opcode::Load,
                        arg,
                        offset,
                        flags: mem,
                    } if arg == cpu && flags.contains(&i32::from(offset)) => {
                        let mem = func.dfg.mem_flags[mem];
                        assert!(!mem.readonly() && !mem.can_move());
                        assert!(!stored, "a flag seed after a flag store");
                        seen += 1;
                    }
                    InstructionData::Store {
                        opcode: Opcode::Store,
                        args,
                        offset,
                        ..
                    } if args[1] == cpu && flags.contains(&i32::from(offset)) => stored = true,
                    _ => {}
                }
            }
        }
        assert_eq!(seen, 1);
        assert!(stored);
    }
}
