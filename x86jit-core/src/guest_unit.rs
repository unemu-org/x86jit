//! What guest code a compiled unit came from (decision-35 §5).

use crate::ir::{IrBlock, IrRegion};
use crate::legacy::{MachineContext, MachineRegime, SegmentClass};

/// Kind of translation unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestUnitKind {
    Block,
    Region,
}

/// The guest identity of a translation unit, built where its compile is
/// requested and carried unchanged to the compiled code's observers.
///
/// Its fields are stable (decision-35 §8). An Application (64-bit) unit has no
/// `context` and no `physical_pc`; its `linear` and `decode_ip` are its RIP. A
/// Machine unit's `context` gives the regime, the CPL
/// ([`MachineContext::cpl`]), paging ([`MachineContext::paging_enabled`]) and
/// CS.D ([`MachineContext::default_operand_bits`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GuestUnit {
    /// A Machine unit is always a block.
    pub kind: GuestUnitKind,
    /// Linear address of the entry: CS base + `decode_ip` for a Machine unit.
    pub linear: u64,
    /// The instruction pointer its bytes were decoded at (RIP, EIP or IP).
    pub decode_ip: u64,
    /// The post-A20 bus address of `decode_ip`; `None` for an Application unit.
    pub physical_pc: Option<u64>,
    /// The Machine context its IR was lifted under; `None` for an Application
    /// unit.
    pub context: Option<MachineContext>,
    /// Guest bytes it covers: a block's extent, or the sum of a region's blocks.
    pub guest_len: u32,
    /// Guest instructions it covers, summed like `guest_len`.
    pub instructions: u32,
}

impl GuestUnit {
    /// An Application block's metadata.
    pub fn block(ir: &IrBlock) -> Self {
        Self {
            kind: GuestUnitKind::Block,
            linear: ir.guest_start,
            decode_ip: ir.guest_start,
            physical_pc: None,
            context: None,
            guest_len: ir.guest_len,
            instructions: ir.icount,
        }
    }

    /// An Application region's metadata.
    pub fn region(region: &IrRegion) -> Self {
        let sum = |field: fn(&IrBlock) -> u32| {
            region
                .blocks
                .iter()
                .fold(0u32, |total, block| total.saturating_add(field(block)))
        };
        Self {
            kind: GuestUnitKind::Region,
            linear: region.entry,
            decode_ip: region.entry,
            physical_pc: None,
            context: None,
            guest_len: sum(|block| block.guest_len),
            instructions: sum(|block| block.icount),
        }
    }

    /// A Machine block's metadata, given the base of the CS cache it was lifted
    /// under and the post-A20 bus address of its first byte. Linear addresses
    /// wrap at 32 bits (SDM Vol 3A §3.4).
    pub fn machine(ir: &IrBlock, cs_base: u32, physical_pc: u64) -> Self {
        Self {
            linear: u64::from(cs_base.wrapping_add(ir.guest_start as u32)),
            physical_pc: Some(physical_pc),
            context: ir.legacy_context,
            ..Self::block(ir)
        }
    }

    /// The unit's name for a host profiler. A Machine unit is
    /// `<regime> r<cpl>[ pg] 0x<linear>` (`pm32 r3 pg 0x00412f40`), with the
    /// regime one of `real`, `bigreal`, `v86`, `pm16` and `pm32` (CS.D). An
    /// Application block is `jit_0x<rip>` and a region `jit_region_0x<rip>`.
    /// Only the regime prefix is stable (decision-35 §8): read the fields, not
    /// the text.
    pub fn symbol(&self) -> String {
        let Some(context) = self.context else {
            let prefix = match self.kind {
                GuestUnitKind::Block => "jit_0x",
                GuestUnitKind::Region => "jit_region_0x",
            };
            return format!("{prefix}{:x}", self.linear);
        };
        let regime = match context.regime {
            MachineRegime::Real if context.segment_class == SegmentClass::Direct => "real",
            MachineRegime::Real => "bigreal",
            MachineRegime::Virtual8086 => "v86",
            MachineRegime::Protected if context.default_operand_bits == 32 => "pm32",
            MachineRegime::Protected => "pm16",
        };
        let paged = if context.paging_enabled { " pg" } else { "" };
        format!("{regime} r{}{paged} 0x{:08x}", context.cpl, self.linear)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuGeneration;

    fn context(
        regime: MachineRegime,
        segment_class: SegmentClass,
        bits: u8,
        cpl: u8,
        paging_enabled: bool,
    ) -> MachineContext {
        MachineContext {
            segment_class,
            generation: CpuGeneration::I386,
            regime,
            default_operand_bits: bits,
            default_address_bits: bits,
            stack_address_bits: bits,
            cpl,
            paging_enabled,
        }
    }

    fn block(guest_start: u64, context: Option<MachineContext>) -> IrBlock {
        IrBlock {
            ops: Vec::new(),
            guest_start,
            temp_count: 0,
            guest_len: 7,
            icount: 3,
            mode: crate::CpuMode::Long64,
            legacy_context: context,
            link_exit: false,
        }
    }

    #[test]
    fn application_units_keep_their_names_and_have_no_context() {
        let ir = block(0x40_3146, None);
        let unit = GuestUnit::block(&ir);
        assert_eq!(unit.symbol(), "jit_0x403146");
        assert_eq!((unit.linear, unit.decode_ip), (0x40_3146, 0x40_3146));
        assert_eq!((unit.context, unit.physical_pc), (None, None));
        assert_eq!((unit.guest_len, unit.instructions), (7, 3));
        let region = GuestUnit::region(&IrRegion {
            entry: 0x40_0000,
            blocks: vec![ir.clone(), ir],
            has_loop: true,
        });
        assert_eq!(region.kind, GuestUnitKind::Region);
        assert_eq!(region.symbol(), "jit_region_0x400000");
        assert_eq!((region.guest_len, region.instructions), (14, 6));
    }

    #[test]
    fn machine_units_name_regime_cpl_paging_and_linear() {
        use MachineRegime::*;
        use SegmentClass::*;
        for (context, cs_base, ip, linear, symbol) in [
            (
                context(Real, Direct, 16, 0, false),
                0x1230,
                0x100,
                0x1330,
                "real r0 0x00001330",
            ),
            (
                context(Real, Checked, 16, 0, false),
                0xffff_0000,
                0xfff0,
                0xffff_fff0,
                "bigreal r0 0xfffffff0",
            ),
            (
                context(Virtual8086, Checked, 16, 3, true),
                0x2000,
                0x10,
                0x2010,
                "v86 r3 pg 0x00002010",
            ),
            (
                context(Protected, Segmented, 16, 1, false),
                0x10_0000,
                0x20,
                0x10_0020,
                "pm16 r1 0x00100020",
            ),
            (
                context(Protected, Flat32, 32, 3, false),
                0,
                0x41_2f40,
                0x41_2f40,
                "pm32 r3 0x00412f40",
            ),
            (
                context(Protected, Segmented, 32, 0, true),
                0xc000_0000,
                0x4000_0010,
                0x10,
                "pm32 r0 pg 0x00000010",
            ),
        ] {
            let ir = block(ip, Some(context));
            let unit = GuestUnit::machine(&ir, cs_base, 0x5000);
            assert_eq!(unit.kind, GuestUnitKind::Block);
            assert_eq!(unit.symbol(), symbol);
            assert_eq!((unit.linear, unit.decode_ip), (linear, ip));
            assert_eq!(unit.physical_pc, Some(0x5000));
            assert_eq!(unit.context, Some(context));
            assert_eq!((unit.guest_len, unit.instructions), (7, 3));
        }
    }
}
