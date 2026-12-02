use super::*;

/// The block pass completes an MMIO transfer in place only after ops whose
/// re-execution repeats them exactly (`BlockPass::device`). No ordinary
/// Flat32 or Segmented lift puts a memory write before another transfer of
/// its instruction today (the census in `vm/device/tests.rs` meets none;
/// its `prefix-op` form witnesses the list on BTS and SHLD), so the
/// classification is also pinned here: every op that writes memory or a
/// port, reads a live field or runs a legacy helper ends the in-place path.
#[test]
fn writes_and_helpers_before_a_transfer_keep_the_handoff() {
    let fault = crate::ir::MemoryAccess::new(4, false, false);
    let effects = [
        IrOp::Store {
            fault,
            addr: Val::Temp(0),
            src: Val::Temp(1),
            size: 4,
            order: crate::ir::MemOrder::None,
        },
        IrOp::AtomicRmw {
            fault,
            old: 2,
            addr: Val::Temp(0),
            src: Val::Temp(1),
            size: 4,
            op: crate::ir::RmwOp::Add,
        },
        IrOp::PortIo {
            port: Val::Imm(0x80),
            value: Val::Temp(1),
            size: 1,
            dir_out: true,
        },
        IrOp::Legacy(L::CheckTaskReturn),
        IrOp::Legacy(L::SharedWalk),
        IrOp::Legacy(L::LiveField {
            dst: 3,
            bus: 0x10000,
            bytes: 4,
            extend: 4,
        }),
    ];
    for op in &effects {
        assert!(!repeats_exactly(op), "{op:?}");
    }
    let repeated = [
        IrOp::ReadReg {
            dst: 0,
            reg: crate::Reg::Rsi,
        },
        IrOp::Load {
            fault,
            dst: 1,
            addr: Val::Temp(0),
            size: 4,
        },
        IrOp::WriteReg {
            reg: crate::Reg::Rax,
            src: Val::Temp(1),
            size: 4,
        },
    ];
    for op in &repeated {
        assert!(repeats_exactly(op), "{op:?}");
    }
}
