//! The code shape and the code place (xj-zw2.9): what a Machine lift and its
//! lowering read besides the guest bytes, and where those bytes are. The
//! block keys are projections of the two: `unit_flags` (the packed flags
//! word of compiled units and chain edges), `edge` (a chain edge's word),
//! `private_key` (the proof maps' decode key), `direct_key` (the shared
//! Direct namespace) and `unit_key` (a compiled unit's identity). Each key
//! keeps its layout, hash and equality; the shape names where their fields
//! come from, and `shape_tests` pins which fields each projection names.
use super::*;

/// What a lift of the code at a place reads besides its bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CodeShape {
    /// The selected model's semantics identity (`LegacyCpuModel`), 0 for none.
    pub(super) model: u64,
    pub(super) regime: MachineRegime,
    /// CS.D: the default operand and address widths, 16 or 32.
    pub(super) operand_bits: u8,
    pub(super) address_bits: u8,
    /// SS.B: the stack-pointer width, 16 or 32.
    pub(super) stack_bits: u8,
    pub(super) class: crate::SegmentClass,
    pub(super) cpl: u8,
    /// CR0.PG.
    pub(super) paging: bool,
    pub(super) a20: bool,
    /// CR0.AM (`lift::legacy::alignment_mask`).
    pub(super) alignment_mask: bool,
    /// MXCSR's RC, FTZ and DAZ (`jit_abi::fp::MODE_MASK`).
    pub(super) fp_mode: u32,
    /// The CS cache: base, limit and attributes.
    pub(super) code_segment: (u32, u32, u16),
}

/// Where a block's bytes are: its decode IP, the linear address and the bus
/// address of its first byte, and its extent (byte length, instruction count).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CodePlace {
    pub(super) decode_ip: u32,
    pub(super) linear: u64,
    pub(super) bus: u64,
    pub(super) extent: (u32, u32),
}

/// A chain edge's key (`MachineTarget::edge`): the unit flags, and with
/// paging on (flags bit 11) the block's linear page and bus frame
/// (decision-32 §4), packed above them.
#[inline(always)]
pub(super) fn edge_key(flags: u32, linear: u64, bus: u64) -> u64 {
    let paged = u64::from((flags >> 11) & 1);
    let page = (((linear >> 12) & 0xf_ffff) << 14) | (((bus >> 12) & 0xf_ffff) << 34);
    u64::from(flags) | (paged * page)
}

impl CodeShape {
    /// The shape of the live state under `context`, derived from it, and `model`.
    #[inline(always)]
    pub(super) fn new(context: MachineContext, cpu: &CpuState, model: u64) -> Self {
        let cs = &cpu.legacy.segments[SegmentId::Cs as usize];
        Self {
            model,
            regime: context.regime,
            operand_bits: context.default_operand_bits,
            address_bits: context.default_address_bits,
            stack_bits: context.stack_address_bits,
            class: context.segment_class,
            cpl: context.cpl,
            paging: context.paging_enabled,
            a20: cpu.legacy.a20_enabled != 0,
            alignment_mask: crate::lift::legacy::alignment_mask(cpu),
            fp_mode: cpu.mxcsr & crate::jit_abi::fp::MODE_MASK,
            code_segment: (cs.base, cs.limit, cs.attributes),
        }
    }

    /// `new` under the selected model, if any (`compiled::machine_model_id`).
    #[inline(always)]
    pub(super) fn live(
        context: MachineContext,
        cpu: &CpuState,
        model: Option<LegacyCpuModel>,
    ) -> Self {
        Self::new(
            context,
            cpu,
            model.map_or(0, |model| model.model_semantics_id),
        )
    }

    /// `MachineBlockKey::flags`: the regime, CS.D, SS.B, the class, CPL, PG,
    /// A20 and CR0.AM. Generated code compares this word; its layout is fixed.
    #[inline(always)]
    pub(super) fn unit_flags(&self) -> u32 {
        let wide = |bits: u8| u32::from(bits == 32);
        (self.regime as u32)
            | wide(self.operand_bits) << 2
            | wide(self.address_bits) << 3
            | wide(self.stack_bits) << 4
            | (self.class as u32) << 5
            | u32::from(self.cpl) << 9
            | u32::from(self.paging) << 11
            | u32::from(self.a20) << 12
            | u32::from(self.alignment_mask) << 13
    }

    /// The chain edge of the code at `linear` and `bus` (`edge_key`).
    #[inline(always)]
    pub(super) fn edge(&self, linear: u64, bus: u64) -> u64 {
        edge_key(self.unit_flags(), linear, bus)
    }

    /// The proof maps' decode key (`LegacyBlockKey`): the model, CS.D, SS.B,
    /// the regime and the FP mode. The context identity `context_id` names
    /// the rest of what the lift reads (`LegacyContextStamp`).
    #[inline(always)]
    pub(super) fn private_key(
        &self,
        owner_id: u64,
        context_id: u64,
        decode_ip: u32,
        linear_fetch: u32,
    ) -> LegacyBlockKey {
        LegacyBlockKey {
            owner_id,
            context_id,
            model_semantics_id: self.model,
            decode_bits: self.operand_bits,
            stack_bits: self.stack_bits,
            regime: self.regime,
            decode_ip,
            linear_fetch,
            mxcsr_mode: self.fp_mode,
        }
    }

    /// The shared Direct namespace's key (`BlockKey::machine_direct`): the
    /// bus address, the FP mode and A20. A hit guards the decode IP and the
    /// `MachineContext`; the VM's one model is fixed before any vCPU exists.
    #[inline(always)]
    pub(super) fn direct_key(&self, bus: u64) -> BlockKey {
        BlockKey::machine_direct(bus, self.fp_mode, self.a20)
    }

    /// A compiled unit's identity (`MachineBlockKey`, decision-34 §4): the
    /// place's bus address, decode IP and extent, the model, the unit flags,
    /// the FP mode and the CS cache, which a Flat32 class implies.
    #[inline(always)]
    pub(super) fn unit_key(&self, place: &CodePlace) -> crate::cache::MachineBlockKey {
        crate::cache::MachineBlockKey {
            physical_pc: place.bus,
            decode_ip: place.decode_ip,
            model_semantics_id: self.model,
            flags: self.unit_flags(),
            mxcsr_mode: self.fp_mode,
            guest_len: place.extent.0,
            icount: place.extent.1,
            code_segment: if self.class == crate::SegmentClass::Flat32 {
                (0, 0, 0)
            } else {
                self.code_segment
            },
        }
    }
}
