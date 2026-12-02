use super::*;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

struct RequestAfterAccess<'a> {
    word: Option<&'a AtomicU64>,
    accesses: Cell<u64>,
    limit: u64,
    value: u64,
}

impl RequestAfterAccess<'_> {
    fn access(&self) {
        let count = self.accesses.get() + 1;
        self.accesses.set(count);
        if count == self.limit {
            if let Some(word) = self.word {
                word.fetch_or(crate::vm::EXIT_REQUESTED, Ordering::Release);
            }
        }
    }
}

impl StrMem for RequestAfterAccess<'_> {
    fn sload(&self, _addr: u64, _elem: u8) -> Result<u64, MemTrap> {
        self.access();
        Ok(self.value)
    }

    fn sstore(&self, _addr: u64, _value: u64, _elem: u8) -> Result<(), MemTrap> {
        self.access();
        Ok(())
    }
}

#[test]
fn exit_request_string_iteration_witness() {
    // SDM Vol 2B, REP/REPE/REPZ/REPNE/REPNZ—Repeat String Operation
    // Prefix, Description and Operation: REP pp. 4-563–4-564,
    // REPE/REPZ pp. 4-565–4-566, REPNE/REPNZ pp. 4-567–4-568.
    // Each loop services interrupts before its next string iteration, keeping
    // the instruction pointer, remaining count and next element pointers.
    for op in [
        StrOp::Movs,
        StrOp::Stos,
        StrOp::Lods,
        StrOp::Cmps,
        StrOp::Scas,
    ] {
        let rep = match op {
            StrOp::Cmps => RepKind::Repe,
            StrOp::Scas => RepKind::Repne,
            _ => RepKind::Rep,
        };
        let word = AtomicU64::new(0);
        let mem = RequestAfterAccess {
            word: Some(&word),
            accesses: Cell::new(0),
            limit: if matches!(op, StrOp::Cmps | StrOp::Movs) {
                6
            } else {
                3
            },
            value: if matches!(op, StrOp::Scas) { 0 } else { 0x5a },
        };
        let mut cpu = CpuState::new();
        cpu.rip = 0x1000;
        cpu.gpr[0] = 0x5a;
        cpu.gpr[RCX] = 8;
        cpu.gpr[RSI] = 0x2000;
        cpu.gpr[RDI] = 0x3000;
        let mut reference = cpu.clone();
        assert!(matches!(
            string_run_interruptible(&mut cpu, &mem, op, 1, rep, 0x1234, 64, 0, 0, Some(&word),),
            Some(StringStop::Interrupted)
        ));
        assert_eq!(cpu.rip, 0x1234);
        assert_eq!(cpu.gpr[RCX], 5);
        let reads_source = matches!(op, StrOp::Movs | StrOp::Lods | StrOp::Cmps);
        let uses_destination = !matches!(op, StrOp::Lods);
        assert_eq!(cpu.gpr[RSI], 0x2000 + if reads_source { 3 } else { 0 });
        assert_eq!(cpu.gpr[RDI], 0x3000 + if uses_destination { 3 } else { 0 });
        assert_eq!(mem.accesses.get(), mem.limit);
        let reference_mem = RequestAfterAccess { word: None, ..mem };
        reference.gpr[RCX] = 3;
        assert!(string_run_interruptible(
            &mut reference,
            &reference_mem,
            op,
            1,
            rep,
            0x1234,
            64,
            0,
            0,
            None,
        )
        .is_none());
        reference.gpr[RCX] = 5;
        assert_eq!(cpu.gpr, reference.gpr);
        assert_eq!(cpu.flags.to_rflags(), reference.flags.to_rflags());
    }
}
