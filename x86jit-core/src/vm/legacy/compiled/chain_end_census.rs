//! Test-only: the chain-end census. Every chain end the aggregate
//! `MachineJitCounters::chain_ends` counts is also charged, by reason, to
//! the block whose exit ended the chain: the last block of the compiled
//! turn, keyed as the cold census keys blocks ([`ColdKey`]), with the form
//! of that block's last instruction ([`LastTransfer`]). Recorded only while
//! `Vcpu::enable_chain_end_census_for_test` is on; compiled only with
//! test-hooks.
use super::*;
use crate::ir::Val;
use crate::legacy::LegacyOp as L;
use std::collections::HashMap;
use std::fmt::Write as _;

/// The control-flow form of a block's last instruction, read from its IR
/// ([`last_transfer`]).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LastTransfer {
    /// No transfer: the block was cut by its length, its page or an
    /// instruction class that ends a block, and continues sequentially.
    #[default]
    Sequential,
    /// A near JMP to a lift-time (or live-field) target.
    JmpDirect,
    /// A near JMP through a register or memory.
    JmpIndirect,
    /// A conditional branch (Jcc).
    Jcc,
    /// A near CALL to a lift-time (or live-field) target.
    CallDirect,
    /// A near CALL through a register or memory.
    CallIndirect,
    /// A near RET.
    Ret,
    /// A near RET imm16.
    RetImm,
    /// A far JMP.
    FarJmp,
    /// A far CALL.
    FarCall,
    /// A far RET (RETF, RETF imm16).
    FarRet,
    /// IRET.
    Iret,
    /// LOOP, LOOPE, LOOPNE or JCXZ/JECXZ.
    Loop,
    /// A string instruction, REP or not (port strings included).
    String,
    /// IN or OUT.
    PortIo,
    /// INT n, INT3, INTO, a trap or a system-call gate.
    Interrupt,
    /// HLT.
    Hlt,
}

impl LastTransfer {
    /// A short name for reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::Sequential => "sequential (cut)",
            Self::JmpDirect => "jmp direct",
            Self::JmpIndirect => "jmp indirect",
            Self::Jcc => "jcc",
            Self::CallDirect => "call direct",
            Self::CallIndirect => "call indirect",
            Self::Ret => "ret",
            Self::RetImm => "ret imm",
            Self::FarJmp => "far jmp",
            Self::FarCall => "far call",
            Self::FarRet => "retf",
            Self::Iret => "iret",
            Self::Loop => "loop/jcxz",
            Self::String => "string",
            Self::PortIo => "in/out",
            Self::Interrupt => "int/trap",
            Self::Hlt => "hlt",
        }
    }
}

/// The form of `ir`'s last instruction: its ops after the last
/// `InsnStart`. The legacy lifter lowers near JMP, CALL and RET all to an
/// `IrOp::Jump`; a near RET is the shape `links::ends_near_return` reads,
/// a near CALL stores (its return address) and writes SP before the jump,
/// and a jump whose target a live field computes (`L::LiveField`) is direct.
pub(super) fn last_transfer(ir: &IrBlock) -> LastTransfer {
    let start = ir
        .ops
        .iter()
        .rposition(|op| matches!(op, IrOp::InsnStart { .. }))
        .map_or(0, |at| at + 1);
    let last = &ir.ops[start..];
    let stores = last.iter().any(|op| {
        matches!(
            op,
            IrOp::Store { .. } | IrOp::Legacy(L::WrappedStore { .. })
        )
    });
    let writes_sp = last.iter().any(|op| {
        matches!(
            op,
            IrOp::WriteReg {
                reg: crate::Reg::Rsp,
                ..
            }
        )
    });
    let live = last
        .iter()
        .any(|op| matches!(op, IrOp::Legacy(L::LiveField { .. })));
    for op in last.iter().rev() {
        let kind = match op {
            IrOp::Legacy(L::Iret { .. }) => LastTransfer::Iret,
            IrOp::Legacy(L::Interrupt { .. } | L::Interrupt20 { .. })
            | IrOp::Trap { .. }
            | IrOp::Syscall { .. } => LastTransfer::Interrupt,
            IrOp::Hlt => LastTransfer::Hlt,
            IrOp::FarJump { .. }
            | IrOp::Legacy(L::Transfer {
                cs: Some(_),
                return_ip: None,
                ..
            }) => LastTransfer::FarJmp,
            IrOp::FarCall { .. }
            | IrOp::Legacy(L::Transfer {
                cs: Some(_),
                return_ip: Some(_),
                ..
            }) => LastTransfer::FarCall,
            IrOp::FarRet { .. } | IrOp::Legacy(L::Return { far: true, .. }) => LastTransfer::FarRet,
            IrOp::Legacy(L::Return {
                far: false,
                pop_extra,
                ..
            }) => {
                if *pop_extra == 0 {
                    LastTransfer::Ret
                } else {
                    LastTransfer::RetImm
                }
            }
            IrOp::Legacy(L::Transfer {
                cs: None,
                ip,
                return_ip,
                ..
            }) => match (return_ip.is_some(), matches!(ip, Val::Imm(_)) || live) {
                (false, true) => LastTransfer::JmpDirect,
                (false, false) => LastTransfer::JmpIndirect,
                (true, true) => LastTransfer::CallDirect,
                (true, false) => LastTransfer::CallIndirect,
            },
            IrOp::LoopCx { .. } | IrOp::Legacy(L::Loop { .. }) => LastTransfer::Loop,
            IrOp::Branch { .. } => LastTransfer::Jcc,
            IrOp::RepString { .. }
            | IrOp::RepStringReal { .. }
            | IrOp::PortString { .. }
            | IrOp::Legacy(L::String { .. } | L::WrappedString { .. }) => LastTransfer::String,
            IrOp::PortIo { .. } => LastTransfer::PortIo,
            IrOp::Call { target, .. } => {
                if matches!(target, Val::Imm(_)) {
                    LastTransfer::CallDirect
                } else {
                    LastTransfer::CallIndirect
                }
            }
            IrOp::Ret { pop_extra, .. } => {
                if *pop_extra == 0 {
                    LastTransfer::Ret
                } else {
                    LastTransfer::RetImm
                }
            }
            IrOp::Jump { target } => {
                let direct = matches!(target, Val::Imm(_)) || live;
                return if super::super::links::ends_near_return(ir) {
                    if returns_extra(last, *target) {
                        LastTransfer::RetImm
                    } else {
                        LastTransfer::Ret
                    }
                } else if stores && writes_sp {
                    if direct {
                        LastTransfer::CallDirect
                    } else {
                        LastTransfer::CallIndirect
                    }
                } else if *target == Val::Imm(ir.next_ip()) {
                    LastTransfer::Sequential
                } else if direct {
                    LastTransfer::JmpDirect
                } else {
                    LastTransfer::JmpIndirect
                };
            }
            _ => continue,
        };
        return kind;
    }
    LastTransfer::Sequential
}

/// Whether a near RET's SP adjustment (`stack_offset`'s `Add`) exceeds the
/// width of the IP it loaded into `ip`: RET imm16.
fn returns_extra(last: &[IrOp], ip: Val) -> bool {
    let Val::Temp(ip) = ip else {
        return false;
    };
    let width = last.iter().find_map(|op| match op {
        IrOp::Load { dst, size, .. } | IrOp::Legacy(L::WrappedLoad { dst, size, .. })
            if *dst == ip =>
        {
            Some(u64::from(*size))
        }
        _ => None,
    });
    let Some(width) = width else {
        return false;
    };
    last.iter().any(|op| {
        matches!(
            op,
            IrOp::Add { b: Val::Imm(delta), .. } if *delta > width && *delta < 0x1_0000 + width
        )
    })
}

/// One exiting block's row of [`ChainEndCensus::blocks`].
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChainEndStats {
    /// The block's guest start (EIP or IP, as its key's second part).
    pub guest_start: u64,
    /// Its linear start: CS base plus `guest_start`.
    pub linear: u64,
    /// Its instruction count.
    pub icount: u32,
    /// The form of its last instruction.
    pub last: LastTransfer,
    /// The chain ends it caused, indexed as `MachineJitCounters::chain_ends`
    /// and named by `MachineJitCounters::CHAIN_END_NAMES`.
    pub ends: [u64; CHAIN_ENDS],
}

/// Test-only: the chain ends of a vCPU by the block whose exit ended the
/// chain. A block is keyed as in [`ColdCensus`] (its bus address,
/// `u64::MAX` if the TLB holds none; its EIP; its key flags). The key's
/// bus address, the linear start and the flags are those of the turn's
/// entry when no far chain ran in the turn, else of the CPU after the turn.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct ChainEndCensus {
    pub blocks: HashMap<ColdKey, ChainEndStats>,
}

impl ChainEndCensus {
    /// The names of [`ChainEndStats::ends`]' entries, in order.
    pub const REASON_NAMES: [&'static str; CHAIN_ENDS] = MachineJitCounters::CHAIN_END_NAMES;

    /// Every row's ends, summed: equal to the aggregate counter's delta
    /// over the census's life.
    pub fn totals(&self) -> [u64; CHAIN_ENDS] {
        let mut total = [0; CHAIN_ENDS];
        for stats in self.blocks.values() {
            for (t, n) in total.iter_mut().zip(stats.ends) {
                *t += n;
            }
        }
        total
    }

    /// The `top` blocks by count for each reason that occurred.
    pub fn report(&self, top: usize) -> String {
        let mut out = String::new();
        let totals = self.totals();
        let all: u64 = totals.iter().sum();
        let _ = writeln!(
            out,
            "chain-end census: {all} chain ends over {} exiting blocks",
            self.blocks.len()
        );
        for (reason, name) in Self::REASON_NAMES.iter().enumerate() {
            if totals[reason] == 0 {
                continue;
            }
            let _ = writeln!(
                out,
                "  {name}: {} ({:.1} %)",
                totals[reason],
                100.0 * totals[reason] as f64 / all.max(1) as f64
            );
            let mut rows: Vec<_> = self
                .blocks
                .iter()
                .filter(|(_, s)| s.ends[reason] != 0)
                .collect();
            rows.sort_by_key(|(key, s)| (std::cmp::Reverse(s.ends[reason]), **key));
            for ((bus, eip, flags), s) in rows.into_iter().take(top) {
                let _ = writeln!(
                    out,
                    "    {:>12} {:>5.1} %  eip {eip:#010x} linear {:#010x} bus {} flags {flags:#06x} \
                     insns {:>3} last {}",
                    s.ends[reason],
                    100.0 * s.ends[reason] as f64 / totals[reason] as f64,
                    s.linear,
                    if *bus == u64::MAX {
                        "none".to_owned()
                    } else {
                        format!("{bus:#010x}")
                    },
                    s.icount,
                    s.last.name(),
                );
            }
        }
        out
    }

    /// Charge the ends of `delta` to `ir`, under `key` and `linear`.
    pub(super) fn record(
        &mut self,
        key: ColdKey,
        linear: u64,
        ir: &IrBlock,
        delta: &[u64; CHAIN_ENDS],
    ) {
        let stats = self.blocks.entry(key).or_insert_with(|| ChainEndStats {
            guest_start: ir.guest_start,
            linear,
            icount: ir.icount,
            last: last_transfer(ir),
            ends: [0; CHAIN_ENDS],
        });
        for (n, d) in stats.ends.iter_mut().zip(delta) {
            *n += d;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legacy::{MachineContext, MachineRegime};
    use crate::CpuGeneration;

    fn context(bits: u8, segment_class: crate::SegmentClass) -> MachineContext {
        MachineContext {
            segment_class,
            generation: CpuGeneration::I386,
            regime: if segment_class == crate::SegmentClass::Direct {
                MachineRegime::Real
            } else {
                MachineRegime::Protected
            },
            default_operand_bits: bits,
            default_address_bits: bits,
            stack_address_bits: bits,
            cpl: 0,
            paging_enabled: false,
        }
    }

    fn lift(code: &[u8], context: MachineContext) -> IrBlock {
        crate::lift::legacy::instruction_for_profile(
            code,
            0x1000,
            context,
            crate::model::profile_for_generation(context.generation),
            false,
        )
        .unwrap_or_else(|e| panic!("{code:02x?}: {e:?}"))
    }

    /// Each control-flow form, lifted for the Flat32 class, the 32-bit and
    /// 16-bit Segmented classes and real mode's Direct class, has its kind.
    #[test]
    fn each_last_instruction_has_its_kind() {
        use LastTransfer as K;
        let wide: &[(&[u8], K)] = &[
            (&[0x90], K::Sequential),
            (&[0x40], K::Sequential),
            (&[0xeb, 0x10], K::JmpDirect),
            (&[0xe9, 0, 1, 0, 0], K::JmpDirect),
            (&[0xff, 0xe0], K::JmpIndirect),
            (&[0xff, 0x23], K::JmpIndirect),
            (&[0x74, 0x10], K::Jcc),
            (&[0x0f, 0x85, 0, 1, 0, 0], K::Jcc),
            (&[0xe8, 0, 1, 0, 0], K::CallDirect),
            (&[0xff, 0xd0], K::CallIndirect),
            (&[0xff, 0x13], K::CallIndirect),
            (&[0xc3], K::Ret),
            (&[0xc2, 8, 0], K::RetImm),
            (&[0xea, 0, 0x20, 0, 0, 0x08, 0], K::FarJmp),
            (&[0x9a, 0, 0x20, 0, 0, 0x08, 0], K::FarCall),
            (&[0xff, 0x2b], K::FarJmp),
            (&[0xcb], K::FarRet),
            (&[0xca, 4, 0], K::FarRet),
            (&[0xcf], K::Iret),
            (&[0xe2, 0xfe], K::Loop),
            (&[0xe3, 0x10], K::Loop),
            (&[0xa5], K::String),
            (&[0xf3, 0xab], K::String),
            (&[0xe6, 0x80], K::PortIo),
            (&[0xec], K::PortIo),
            (&[0xcd, 0x21], K::Interrupt),
            (&[0xcc], K::Interrupt),
            (&[0xf4], K::Hlt),
        ];
        for (class, bits) in [
            (crate::SegmentClass::Flat32, 32),
            (crate::SegmentClass::Segmented, 32),
            (crate::SegmentClass::Segmented, 16),
            (crate::SegmentClass::Direct, 16),
        ] {
            for &(code, kind) in wide {
                // The 16-bit forms of the 32-bit immediates are narrower.
                let code: Vec<u8> = match (bits, code) {
                    (16, [0xe9, ..]) => vec![0xe9, 0, 1],
                    (16, [0x0f, 0x85, ..]) => vec![0x0f, 0x85, 0, 1],
                    (16, [0xe8, ..]) => vec![0xe8, 0, 1],
                    (16, [0xea, ..]) => vec![0xea, 0, 0x20, 0x08, 0],
                    (16, [0x9a, ..]) => vec![0x9a, 0, 0x20, 0x08, 0],
                    _ => code.to_vec(),
                };
                let ir = lift(&code, context(bits, class));
                assert_eq!(
                    last_transfer(&ir),
                    kind,
                    "{class:?} {bits}: {code:02x?} {:?}",
                    ir.ops
                );
            }
        }
    }
}
