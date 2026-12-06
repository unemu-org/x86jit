//! Instruction-boundary refetch (spec.md §10, SDM Vol 3A §14.6).
use super::*;

#[derive(Clone)]
pub(super) struct Position {
    current: IrOp,
    suffix: Vec<(FlagMask, IrOp)>,
    pub next: u64,
    remaining: u32,
    pub helper_store: bool,
}

impl Translator<'_, '_> {
    pub(super) fn smc_position(&mut self, ops: &[IrOp], masks: &[FlagMask], index: usize) {
        self.smc = None;
        if self.machine.is_some() {
            return; // Machine already carries ACCESS_STOP to its next marker.
        }
        let Some(end) = (index + 1..ops.len()).find(|&i| matches!(ops[i], IrOp::InsnStart { .. }))
        else {
            return; // No stale instruction remains in this block.
        };
        let IrOp::InsnStart { guest_addr: next } = ops[end] else {
            unreachable!()
        };
        self.smc = Some(Position {
            current: ops[index].clone(),
            suffix: masks[index + 1..end]
                .iter()
                .copied()
                .zip(ops[index + 1..end].iter().cloned())
                .collect(),
            next,
            remaining: ops[end..]
                .iter()
                .filter(|op| matches!(op, IrOp::InsnStart { .. }))
                .count() as u32,
            helper_store: false,
        });
    }

    fn smc_notice(&mut self) -> Value {
        let ptr = self.load_mem(MEMCTX_DISPATCH_WORD_PTR);
        self.builder
            .ins()
            .atomic_load(types::I64, MemFlagsData::trusted(), ptr)
    }

    /// Reuse the precise code-page result of the existing cold store helper.
    pub(super) fn smc_store_exit(&mut self, code: Value) {
        if self.smc.is_some() {
            self.smc_fork(code, true);
        }
    }

    pub(super) fn smc_helper_exit(&mut self) {
        if !self.smc.as_ref().is_some_and(|p| p.helper_store) {
            return;
        }
        let notice = self.smc_notice();
        self.smc_fork(notice, false);
    }

    fn smc_fork(&mut self, stop: Value, finish_access: bool) {
        let position = self.smc.take().unwrap();
        let cold = self.builder.create_block();
        let hot = self.builder.create_block();
        self.builder.set_cold_block(cold);
        if finish_access {
            // The no-refetch tail is reached only from the gated store helper.
            self.builder.set_cold_block(hot);
        }
        self.builder.ins().brif(stop, cold, &[], hot, &[]);
        self.builder.seal_block(cold);
        self.builder.seal_block(hot);
        self.builder.switch_to_block(cold);

        // The cold path completes the already-started instruction's IR suffix.
        // Keep its compile-time caches separate; SSA Variables merge region state
        // along actual CFG edges. Further transfers still notify, but cannot cut
        // this continuation before the instruction is complete.
        let saved = (
            self.temps.clone(),
            self.gpr_cache,
            self.pending_flags,
            self.instruction_flags.clone(),
            self.full_flag_mask,
            self.flag_recipe,
            self.flag_values,
            self.checked_ea.clone(),
            self.preflighted_stores.clone(),
            self.aligned_store_addrs.clone(),
            self.stack_access,
            self.access_bytes,
            self.exception_cause,
        );
        if finish_access {
            self.finish_instruction_access(&position.current);
        }
        let mut terminated = false;
        for (mask, op) in &position.suffix {
            if self.op_with_flags(*mask, op) {
                terminated = true;
                break;
            }
            self.finish_instruction_access(op);
        }
        if !terminated {
            let rip = self.iconst(position.next);
            self.store_cpu(self.offsets.rip, rip);
            // Entry charged the whole sub-block. Undo only its unexecuted tail;
            // previous region iterations stay charged and fuel stays spent once.
            if self.icount {
                let ptr = self.load_mem(MEMCTX_ICOUNT_PTR);
                let count = self
                    .builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), ptr, 0);
                let count = self
                    .builder
                    .ins()
                    .iadd_imm_s(count, -i64::from(position.remaining));
                self.builder
                    .ins()
                    .store(MemFlagsData::trusted(), count, ptr, 0);
            }
            self.ret(RET_CONTINUE); // Recovers flags and flushes region GPRs/fuel.
        }
        (
            self.temps,
            self.gpr_cache,
            self.pending_flags,
            self.instruction_flags,
            self.full_flag_mask,
            self.flag_recipe,
            self.flag_values,
            self.checked_ea,
            self.preflighted_stores,
            self.aligned_store_addrs,
            self.stack_access,
            self.access_bytes,
            self.exception_cause,
        ) = saved;
        self.smc = Some(position);
        self.builder.switch_to_block(hot);
    }
}
